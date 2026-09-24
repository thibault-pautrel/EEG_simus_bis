# file: experiments/run_federated_experiment.py
"""
Entry point for federated SPDNet / EEGNet experiments, with or without
record-level differential privacy (DP-RFedProj).

Data source is exactly one of:
  --dataset            a MOABB motor-imagery dataset; clients = groups of subjects
                       (subject-based, non-IID partitioning).
  --synthetic-clients  a pre-generated synthetic SPD .npz; each stored client
                       becomes an FL client.

Models
  spdnet   single BiMap(d -> hidden_dim) block on SPD covariances; the BiMap weight
           is an unparametrized Stiefel point, re-projected by the polar factor after
           every optimiser step.  No dropout, no head max-norm.
  eegnet   the Lawhern et al. (2018) CNN on raw trials; dropout and the Keras
           max-norm constraints are part of the architecture and apply in every arm.

Aggregation (federated/aggregation.py): fedavg | projavg | rlavg | retavg.
BatchNorm is never aggregated -- it stays local to each client (FedBN).

Differential privacy (--dp-enabled).  Record-level, substitution adjacency, over
the FEDERATED parameters only.  Each local step draws an independent size-B
minibatch without replacement, projects the per-sample gradients onto the tangent
space at the current iterate, clips the joint norm to C, averages, and adds ambient
Gaussian noise projected back onto the tangent space:

    g~ = (1/B) sum_l clip_C( P_x grad f(x; z_l) ) + P_x xi,   xi ~ N(0, sigma^2 I).

sigma is calibrated once, before training, so that the composition of the
T * local_epochs * ceil(m_max/B) subsampled-Gaussian steps meets (target_eps,
target_delta) -- see federated/privacy/orchestration.py.  C is a FIXED
hyperparameter: the median of the per-sample gradient norms measured once, on the
held-out (public) split of the initial global model.  It is never recalibrated.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.registry import DATASET_CONFIGS
from federated.fl_config import FLConfig
from federated.server import FLServer, create_fl_clients
from models.eegnet import create_eegnet
from models.spdnet import create_spdnet, fix_batch_norm_dtype
from utils.reproducibility import log_environment, set_seed


def _global_n_classes(clients: List[Any], verbose: bool = True) -> int:
    """Size of the GLOBAL label space, as the union over clients.

    Under subject-based label skew a single client can be missing a class, so
    deriving the head width from one client would build too small a classifier and
    crash training.  Labels are contiguous 0..K-1 by construction (filter_binary_task
    remaps them), so max + 1 is the head width; a gap would only over-allocate.
    """
    seen = set()
    for c in clients:
        seen.update(c.info.get("classes") or range(c.info["n_classes"]))
    if not seen:
        raise ValueError("No labels found on any client.")
    n_classes = max(seen) + 1
    if verbose and n_classes != clients[0].info["n_classes"]:
        print(f"[info] global n_classes={n_classes} (client 0 saw "
              f"{clients[0].info['n_classes']}); using the union across clients.")
    return int(n_classes)


def _build_global_model(config: FLConfig, data_info: Dict[str, Any],
                        n_classes: int, device: torch.device,
                        verbose: bool = True) -> nn.Module:
    if config.model_type.lower() == "spdnet":
        # hidden_dims / epsilons OVERRIDE the scalar hidden_dim / epsilon that
        # get_model_params() supplies; empty means the historical single block.
        model = create_spdnet(
            n_classes=n_classes,
            n_channels=data_info["n_channels"],
            seed=config.seed,
            hidden_dims=getattr(config, "spdnet_hidden_dims", "") or None,
            epsilons=getattr(config, "spdnet_epsilons", "") or None,
            track_clipping=bool(getattr(config, "spdnet_track_clipping", False)),
            strict_epsilons=not bool(getattr(config, "spdnet_allow_flat_epsilons", False)),
            **config.get_model_params(),
        )
        model.to(device)
        fix_batch_norm_dtype(model, device)          # SPD batch-norm dtype, if enabled
        if verbose:
            chain = " -> ".join(str(d) for d in [data_info["n_channels"]] + model.hidden_dims)
            print(f"[SPDNet] {model.depth} BiMap block(s): {chain}   "
                  f"ReEig eps = {model.epsilons}")
    else:
        model = create_eegnet(
            n_classes=n_classes,
            n_channels=data_info["n_channels"],
            n_timepoints=data_info["n_timepoints"],
            sampling_rate=data_info["sampling_rate"],
            **config.get_model_params(),
        )
        model.to(device)
    return model


def run_federated_experiment(
    config: FLConfig,
    dataset_name: str,
    subjects: List[int],
    save_dir: str,
    verbose: bool = True,
    synthetic_clients: str | None = None,
) -> Dict[str, Any]:
    """Run one federated experiment end to end and write its artefacts to `save_dir`.

    Returns the results dict (also saved as fl_results.json).
    """
    os.makedirs(save_dir, exist_ok=True)
    set_seed(config.seed, deterministic=config.deterministic)

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    if verbose:
        print(f"\n{'=' * 70}")
        print("FEDERATED LEARNING EXPERIMENT")
        print(f"{'=' * 70}")
        print(f"Dataset:             {dataset_name}")
        print(f"Model:               {config.model_type}")
        print(f"Aggregation:         {config.fl_aggregation}")
        print(f"Rounds:              {config.fl_rounds}")
        print(f"Local epochs:        {config.fl_local_epochs}")
        print(f"Subjects per client: {config.fl_subjects_per_client}")
        print(f"DP:                  {'on' if config.dp_enabled else 'off'}")
        print(f"Device:              {device}")
        print(f"{'=' * 70}\n")

    config.save(save_dir)
    log_environment(save_dir)

    # ---- clients: synthetic SPD splits, or real EEG via MOABB ----------------
    if synthetic_clients is not None:
        from data.synthetic import load_clients
        from federated.server import create_fl_clients_synthetic
        clients = create_fl_clients_synthetic(
            load_clients(synthetic_clients), config, device, verbose=verbose)
    else:
        clients = create_fl_clients(
            dataset_name=dataset_name,
            all_subjects=subjects,
            subjects_per_client=config.fl_subjects_per_client,
            config=config,
            device=device,
            verbose=verbose,
        )
    if not clients:
        raise ValueError("No clients created. Check the subject list.")

    # Scarce-calibration regime: keep only a fixed number of TRAINING trials per client.
    # Applied here, right after the clients are built and before anything reads
    # n_samples, so the aggregation weights and (under DP) the subsampling rate are
    # computed on the capped sizes rather than on the original ones.
    cap = int(getattr(config, "fl_max_train_per_client", 0) or 0)
    if cap > 0:
        from federated.subsample import cap_client_train
        cap_client_train(clients, cap, config.seed, verbose=verbose)

    frac = float(getattr(config, "fl_train_fraction_per_client", 1.0) or 1.0)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"train fraction must be in (0, 1], got {frac}")
    if frac < 1.0:
        if cap > 0:
            raise ValueError("--max-train-per-client and --train-fraction-per-client "
                             "are exclusive")
        from federated.subsample import fraction_client_train
        fraction_client_train(clients, frac, config.seed, verbose=verbose)

    # n_channels / n_timepoints / sampling_rate are shared across clients; the label
    # space is not (see _global_n_classes).
    data_info = clients[0].info
    n_classes = _global_n_classes(clients, verbose=verbose)

    # ---- global model --------------------------------------------------------
    global_model = _build_global_model(config, data_info, n_classes, device, verbose)
    n_params = sum(p.numel() for p in global_model.parameters())
    if verbose:
        print(f"\nGlobal model: {global_model.__class__.__name__} "
              f"({n_params:,} parameters)\n")

    for client in clients:
        client.set_model(global_model)

    # ---- DP setup: fixed clip C, calibrated sigma, realized (eps, delta) ------
    # Runs BEFORE any training: C is the median per-sample gradient norm on the
    # held-out split of the INITIAL global model, and is held fixed thereafter (the
    # convergence theorem treats it as a hyperparameter).  setup_dp writes the clip
    # and the noise std onto the config; DPFLClient reads them each round.
    dp_budget = None
    if config.dp_enabled:
        from federated.privacy.orchestration import setup_dp
        dp_budget = setup_dp(config, clients, global_model,
                             nn.CrossEntropyLoss(), device, verbose=verbose)

    # ---- federated training --------------------------------------------------
    server = FLServer(global_model=global_model, config=config, device=device)
    criterion = nn.CrossEntropyLoss()

    if verbose:
        print(f"\n{'=' * 70}")
        print("Starting federated training")
        print(f"{'=' * 70}")

    # THE PROTOCOL, identical to the centralised one in training/train_loop.py.
    # config.selection_metric (default 'val_loss', pooled as `global_val_loss`) drives
    # the plateau schedule, the stopping rule below, and which round is reported.  The
    # parameters kept are those of the round that reaches the best value, and that
    # round's test metrics are the reported ones -- so selection and reporting use the
    # same pooled estimator on two disjoint splits, exactly as centralised.
    #
    # This replaces reporting the LAST round.  That rule existed for the probe arm,
    # whose head is pinned at a random initialisation during the rounds and whose
    # per-round validation figures therefore do not mean what they mean elsewhere.  The
    # probe arms are out of the paper, so the exception they justified goes with them,
    # and `last_round_metrics` in the results file keeps the old number available.
    sel_key, sel_min = server.selection_rule()
    stop_patience = int(getattr(config, 'early_stop_patience', 0) or 0)
    report_rule = str(getattr(config, 'report_rule', 'selected'))
    if report_rule == 'last' and stop_patience > 0:
        raise ValueError("report_rule='last' needs early_stop_patience=0: with early "
                         "stopping, the last round is chosen by the validation data.")
    best_val = float('inf') if sel_min else -float('inf')
    stale = 0
    for round_num in range(1, config.fl_rounds + 1):
        server.run_round(round_num=round_num, clients=clients,
                         criterion=criterion, verbose=verbose)
        # In local-only mode each client owns its stopping rule (server side); the run
        # ends when they have all stopped, not on a pooled criterion.
        if bool(getattr(config, 'fl_local_only', False)):
            if getattr(server, 'all_clients_stopped', False):
                if verbose:
                    print(f"\n[early stop] every client has stopped; ending at round "
                          f"{round_num} of {config.fl_rounds}")
                break
            continue
        if stop_patience > 0:
            hist = server.round_history.get(sel_key) or []
            if hist:
                improved = (hist[-1] < best_val) if sel_min else (hist[-1] > best_val)
                if improved:
                    best_val, stale = hist[-1], 0
                else:
                    stale += 1
                    if stale >= stop_patience:
                        if verbose:
                            print(f"\n[early stop] no improvement of {sel_key} for "
                                  f"{stale} rounds; stopping at round {round_num} "
                                  f"of {config.fl_rounds}")
                        break

    # ---- post-training personalisation of the local head ---------------------
    # Second half of the local-FC design: during training the head is pinned (it sits
    # above the federated trunk, so a head that moved on the private records would carry
    # them into the RELEASED gradients).  Here, after the LAST release, each client
    # re-fits it on its own records.  Nothing is published afterwards, so this is
    # post-processing and costs nothing in the budget.
    #
    # Run for the non-private local-FC arm too: the head must get the same treatment on
    # both sides of the privacy axis, or the measured cost of privacy absorbs the
    # difference between a pinned head and a trained one.
    from federated.personalization import (
        parse_epoch_grid, parse_weight_decays, personalize_and_evaluate,
    )
    personalized_metrics = None
    _fc_mode = str(getattr(config, "local_fc_mode", "trained"))
    _needs_personalisation = (bool(getattr(config, "fl_local_fc", False))
                              and _fc_mode == "frozen_init")
    if _needs_personalisation and max(
            parse_epoch_grid(getattr(config, "local_fc_epoch_grid", "200")) or (0,)) > 0:
        # Same learning rate and batch size as the run itself; only the weight decay is
        # tuned, on each client's own validation split.
        personalized_metrics = personalize_and_evaluate(
            clients, server.best_state_dict or server.global_state_dict,
            criterion, device,
            lr=float(config.learning_rate),
            epoch_grid=parse_epoch_grid(config.local_fc_epoch_grid),
            weight_decays=parse_weight_decays(config.local_fc_weight_decays),
            selection=str(config.local_fc_selection),
            verbose=verbose)

    # ---- results -------------------------------------------------------------
    # HEADLINE = the SELECTED round, the one reaching the best pooled validation loss.
    # `final_metrics` keeps its name so that every analysis script reading it keeps
    # working, but it now holds that round's metrics rather than the last round's.  The
    # last round is kept beside it under `last_round_metrics`, which is what a
    # convergence check wants: a run whose selected round IS the last one has not
    # plateaued.
    last_round_metrics = server.get_final_metrics()
    sel_round, sel_metrics = server.get_selected_round(
        report_metrics=("global_test_acc", "global_test_f1"),
    )
    if report_rule == 'last':
        final_metrics = last_round_metrics
    else:
        final_metrics = server.get_metrics_at_round(sel_round) or last_round_metrics

    server.save_global_model(os.path.join(save_dir, "global_model_final.pt"))
    with open(os.path.join(save_dir, "fl_history.json"), "w") as f:
        json.dump(server.round_history, f, indent=2)

    results = {
        "config": config.to_dict(),
        "model": {
            "type": config.model_type,
            "n_classes": n_classes,
            "n_parameters": n_params,
        },
        "fl_info": {
            "n_clients": len(clients),
            "subjects_per_client": config.fl_subjects_per_client,
            "rounds": config.fl_rounds,
            "local_epochs": config.fl_local_epochs,
            "aggregation": config.fl_aggregation,
            "client_subjects": [c.subjects for c in clients],
            "client_train_samples": [c.n_samples for c in clients],
        },
        "dp_budget": dp_budget,
        # Personalised metrics are the reported ones in the local-FC arm with a pinned
        # head: `final_metrics` there measures the model BEFORE the heads are fitted,
        # i.e. with a random classifier, and is kept only for reference.
        "personalized_metrics": personalized_metrics,
        "report_rule": report_rule,
        "final_metrics": final_metrics,                    # <- reported (see report_rule)
        "last_round_metrics": last_round_metrics,          # <- reference / convergence
        "selection": {
            "metric": sel_key,
            "round": sel_round,
            "score": server.best_score,
            "n_rounds_run": (server.round_history.get("round") or [None])[-1],
            "rounds_budget": config.fl_rounds,
            # True means the budget was exhausted without the stopping rule firing, i.e.
            # the run has not plateaued and the horizon has to be raised before the
            # number is reported.
            "hit_budget": bool((server.round_history.get("round") or [0])[-1]
                               >= config.fl_rounds),
            **sel_metrics,
        },
        "round_history": server.round_history,
    }

    with open(os.path.join(save_dir, "fl_results.json"), "w") as f:
        json.dump(results, f, indent=2,
                  default=lambda x: float(x) if isinstance(x, np.floating) else x)

    if verbose:
        print(f"\n{'=' * 70}")
        print("Experiment complete")
        print(f"{'=' * 70}")
        print(f"Selected round ({sel_key}): {sel_round} of "
              f"{(server.round_history.get('round') or [0])[-1]} run "
              f"(budget {config.fl_rounds})")
        print(f"Test acc (pooled): {final_metrics.get('global_test_acc', float('nan')):.4f}")
        print(f"Test F1 (macro):   {final_metrics.get('global_test_f1', float('nan')):.4f}")
        print(f"[ref] last round: "
              f"acc={last_round_metrics.get('global_test_acc', float('nan')):.4f}, "
              f"F1={last_round_metrics.get('global_test_f1', float('nan')):.4f}")
        if dp_budget is not None:
            print(f"DP: C={dp_budget['C']:.4g}  sigma={dp_budget['sigma']:.4g}  "
                  f"mu0={dp_budget['mu0']:.4g}  "
                  f"(eps={dp_budget['realized_eps']:.4g}, "
                  f"delta={dp_budget['delta']:.0e})")
        print(f"Results: {save_dir}")
        print(f"{'=' * 70}\n")

    return results


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(
        description="Federated SPDNet/EEGNet experiment (real EEG or synthetic SPD "
                    "clients), with optional record-level DP.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # -- data source: exactly one of --dataset / --synthetic-clients -----------
    p.add_argument("--dataset", type=str, default=None, choices=sorted(DATASET_CONFIGS),
                   help="MOABB dataset (real EEG); clients = groups of subjects.")
    p.add_argument("--synthetic-clients", type=str, default=None,
                   help="Path to a synthetic SPD .npz; each stored client becomes an "
                        "FL client. Mutually exclusive with --dataset.")
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="Subject IDs (real EEG). Default: all subjects of the dataset.")
    p.add_argument("--task", type=str, default="all_classes",
                   choices=["binary", "all_classes", "no_rest"])

    # -- federated -------------------------------------------------------------
    p.add_argument("--aggregation", type=str, default="fedavg",
                   choices=["fedavg", "projavg", "rlavg", "retavg"])
    p.add_argument("--subjects-per-client", type=int, default=5,
                   help="Real EEG only; subjects grouped per client.")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=6)
    p.add_argument("--client-fraction", type=float, default=1.0,
                   help="Fraction of clients sampled per round. Participation is "
                        "observable to the server (HBC), so it brings NO privacy "
                        "amplification; it is a utility/systems knob only.")
    p.add_argument("--local-fc", dest="local_fc", action="store_true",
                   help="Keep the classifier head strictly local (personalized pFL); "
                        "only BiMap/conv weights are aggregated. Default: full-FC "
                        "(the head is aggregated and inside the DP scope).")
    p.add_argument("--weight-by-samples", action="store_true",
                   help="Weight aggregation by client sample count (default: uniform).")
    p.add_argument("--local-val-size", type=float, default=0.10,
                   help="Validation fraction of the GLOBAL split, shared with the "
                        "centralized runs. Also the public split used for the DP clip "
                        "constant and the BatchNorm freeze.")
    p.add_argument("--local-test-size", type=float, default=0.15,
                   help="Test fraction of the global split (shared with centralized).")

    # -- model -----------------------------------------------------------------
    p.add_argument("--model", type=str, default="spdnet", choices=["spdnet", "eegnet"])
    p.add_argument("--hidden-dim", type=int, default=None,
                   help="SPDNet BiMap output dim (<= n_channels). Default: n_channels//2.")
    p.add_argument("--epsilon", type=float, default=1e-4,
                   help="SPDNet ReEig eigenvalue threshold.")
    p.add_argument("--use-batch-norm", action="store_true",
                   help="SPD batch norm. INCOMPATIBLE with --dp-enabled: its running "
                        "Frechet mean would be updated on the private batch, breaking "
                        "the 2C/B per-sample sensitivity.")
    tn = p.add_mutually_exclusive_group()
    tn.add_argument("--trace-normalize", dest="trace_normalize", action="store_true")
    tn.add_argument("--no-trace-normalize", dest="trace_normalize", action="store_false")
    p.set_defaults(trace_normalize=True)

    # -- covariance (real EEG, SPDNet) ----------------------------------------
    p.add_argument("--cov-estimator", type=str, default="scm", choices=["scm", "lwf"])
    p.add_argument("--cov-shrinkage", type=float, default=0.0)
    p.add_argument("--cov-regularization", type=float, default=0.0)

    # -- training --------------------------------------------------------------
    p.add_argument("--batch-size", type=int, default=64,
                   help="Local batch size B. Under DP this is the SENSITIVITY batch "
                        "size (Delta = 2C/B) and the per-step subsampling size; it "
                        "must satisfy B <= min_i m_i.")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-schedule", type=str, default="none",
                   choices=["none", "cosine", "step", "plateau"])
    p.add_argument("--lr-plateau-patience", type=int, default=20,
                   help="Rounds without a new best validation accuracy before the rate "
                        "is halved, for --lr-schedule plateau.")
    p.add_argument("--lr-plateau-factor", type=float, default=0.5,
                   help="Multiplier applied at each plateau.")
    p.add_argument("--local-trunk", dest="local_trunk", action="store_true",
                   help="Keep EVERYTHING EXCEPT the classifier head local, and aggregate "
                        "only the head. The mirror image of --local-fc, and the fourth "
                        "cell of the trunk x head factorial: personal representation, "
                        "shared decision rule. It is what isolates the contribution of "
                        "the trunk, since the head is then the only thing federation "
                        "provides. Refused together with --local-fc or --local-only.")
    p.add_argument("--local-only", dest="local_only", action="store_true",
                   help="No broadcast and no aggregation: every client trains and is "
                        "evaluated on its own model. Gives the purely local upper bound "
                        "for the personalised arms, with a learned BiMap -- the "
                        "per-client tangent baseline is the same thing without one.")
    p.add_argument("--early-stop-patience", type=int, default=150,
                   help="Stop after this many rounds without a STRICT improvement of "
                        "the selection metric (0 disables and runs the full budget). "
                        "The reported round is the SELECTED one, so stopping only "
                        "avoids burning the rest of the budget after the best round "
                        "has been seen. Same value as the centralised patience.")
    p.add_argument("--selection-metric", type=str, default="val_loss",
                   choices=["val_loss", "val_acc"],
                   help="Drives the plateau schedule, the stopping rule AND which "
                        "round is reported -- all three, on purpose. 'val_loss' is the "
                        "pooled validation cross-entropy: continuous, so it keeps "
                        "ranking models after the accuracy has saturated and it does "
                        "not sit on the ties a few dozen validation predictions "
                        "produce. Identical to the centralised setting.")
    p.add_argument("--lr-min", type=float, default=1e-4)
    p.add_argument("--resample", type=float, default=128.0,
                   help="Target sampling rate (Hz); 0 keeps native. Never upsamples.")

    # -- differential privacy --------------------------------------------------
    p.add_argument("--dp-enabled", action="store_true",
                   help="Record-level DP on the federated parameters: per-sample "
                        "tangent clip + averaged tangent Gaussian noise, per-step "
                        "without-replacement subsampling.")
    p.add_argument("--dp-target-eps", type=float, default=3.0)
    p.add_argument("--dp-target-delta", type=float, default=1e-5)
    p.add_argument("--dp-clip-C", type=float, default=None,
                   help="Pin the clip constant C. Default (None): C = median of the "
                        "per-sample federated gradient norms, pooled across clients, "
                        "measured ONCE on the public split of the initial global model "
                        "and held fixed. inf disables clipping.")
    p.add_argument("--report", type=str, default="selected",
                   choices=["selected", "last"],
                   help="Round whose metrics are reported: the one selected on "
                        "--selection-metric, or the last one. 'last' requires "
                        "--early-stop-patience 0.")
    p.add_argument("--dp-accounting", type=str, default="ours",
                   choices=["ours", "prirfed"],
                   help="Accounting that calibrates sigma to (eps, delta). 'prirfed': "
                        "PriRFed Theorem 7 at rho = 1, for the comparison baseline.")
    p.add_argument("--dp-sigma-override", type=float, default=None,
                   help="Train at this EXACT noise std sigma instead of calibrating to "
                        "(eps, delta) -- e.g. PriRFed's Theorem-7 sigma_A. This is a "
                        "REAL sigma (the std added to the averaged clipped gradient), "
                        "on the same scale as C; regenerate clip_report before using "
                        "it. setup_dp then skips calibration and reports the realized "
                        "eps at this sigma.")
    p.add_argument("--eegnet-norm-type", type=str, default="batch",
                   choices=["batch", "group", "none"],
                   help="EEGNet normalisation. 'batch': the published architecture -- "
                        "BatchNorm, and under DP its statistics are frozen on the "
                        "public split (batch statistics would make every per-sample "
                        "gradient depend on the whole batch and break Delta=2C/B). "
                        "'group': ABLATION -- GroupNorm normalises within each sample, "
                        "so the sensitivity holds with nothing frozen and NO public "
                        "split is needed. 'none': ABLATION -- no normalisation layer at "
                        "all, which removes the federation question for normalisation "
                        "entirely; re-tune the learning rate and the batch size for it "
                        "rather than inheriting them. Ignored for spdnet.")
    p.add_argument("--eegnet-norm-scope", type=str, default="local",
                   choices=["local", "federated"],
                   help="Federation scope of the normalisation parameters. 'local': "
                        "never aggregated, frozen at init under DP. With norm-type "
                        "batch this is FedBN. 'federated': aggregated like any other "
                        "parameter and inside the DP scope. With norm-type batch this "
                        "is the SHARED-BATCHNORM arm -- affine AND running statistics "
                        "averaged, i.e. plain FedAvg, which is what FedBN is defined "
                        "against. Ignored for --eegnet-norm-type none.")
    p.add_argument("--eegnet-norm-groups", type=int, default=4,
                   help="GroupNorm group count, clamped down to a divisor of each "
                        "channel width. 1 = LayerNorm over channels.")
    p.add_argument("--local-fc-mode", type=str, default="trained",
                   choices=["trained", "frozen_init", "dp_trained", "public"],
                   help="How the local head is handled during the rounds (--local-fc "
                        "only). 'trained': it trains on the client's own records each "
                        "round -- NON-PRIVATE runs only, it breaks record-level DP. "
                        "'frozen_init': pinned at its data-independent initialisation "
                        "and re-fitted locally AFTER the last round; valid with and "
                        "without DP, uses no public data, and is the same algorithm on "
                        "both sides of the privacy axis. 'dp_trained': DP only, the head "
                        "trains during the rounds from the CLIPPED AND NOISED gradient "
                        "-- FedPer under DP; it stays out of the aggregation but sits in "
                        "the DP scope, so the sensitivity benefit of holding it out is "
                        "given up. 'public': DP only, personalised each round on the "
                        "client's public split, then frozen.")
    p.add_argument("--hidden-dims", type=str, default="",
                   help="SPDNet depth: comma-separated BiMap output dimensions, e.g. "
                        "'16,8'. Overrides --hidden-dim. Empty keeps the single block.")
    p.add_argument("--epsilons", type=str, default="",
                   help="One ReEig threshold per block, STRICTLY INCREASING, e.g. "
                        "'1e-4,1e-2'. Required with --hidden-dims: with semi-orthogonal "
                        "weights a non-increasing threshold leaves the later ReEig layers "
                        "acting as the identity, and depth buys nothing.")
    p.add_argument("--allow-flat-epsilons", dest="allow_flat_epsilons",
                   action="store_true",
                   help="Accept a non-increasing ReEig schedule. ONLY for the collapse "
                        "control: two blocks at equal thresholds are provably equivalent "
                        "to one, so this arm demonstrates the collapse rather than "
                        "assuming it. Never for a headline result.")
    p.add_argument("--track-clipping", dest="track_clipping", action="store_true",
                   help="Record how much each ReEig actually changes its input, to check "
                        "whether the nonlinearity does anything on this data.")
    p.add_argument("--max-train-per-client", type=int, default=0,
                   help="Keep at most this many training trials per client (0 = all); "
                        "validation and test are untouched. The subset depends only on "
                        "the seed and the client index, so every arm and the tangent "
                        "baseline see exactly the same trials.")
    p.add_argument("--train-fraction-per-client", type=float, default=1.0,
                   help="Keep this fraction of each client's training trials (1.0 = "
                        "all). Stratified by class, nested across fractions, "
                        "deterministic in (seed, client index).")
    p.add_argument("--freeze-trunk", dest="freeze_trunk", action="store_true",
                   help="Pin the feature extractor at its initialisation and train only "
                        "the classifier head. The random-feature control: it measures how "
                        "much the LEARNED subspace is worth, against a random one.")
    p.add_argument("--local-fc-epoch-grid", type=str, default="25,50,100,200",
                   help="Ascending comma-separated epoch budgets for the post-training "
                        "head fit. The head is trained ONCE to the largest and "
                        "snapshotted at each, so the grid costs nothing extra. '0' "
                        "disables the fit. Applies wherever --local-fc-mode is "
                        "'frozen_init'.")
    p.add_argument("--local-fc-selection", type=str, default="wd_and_epochs",
                   choices=["fixed", "wd_only", "wd_and_epochs"],
                   help="What the head fit selects on each client's own validation split, "
                        "by validation loss. 'fixed': nothing. 'wd_only': the weight "
                        "decay, at the last epoch of the grid. 'wd_and_epochs': both, "
                        "per client.")
    p.add_argument("--local-fc-weight-decays", type=str, default="0,1e-3,1e-1",
                   help="Ascending comma-separated weight-decay grid for the head fit, "
                        "selected on each client's own VALIDATION split jointly with the "
                        "epoch count. Kept short on purpose: every (weight decay, epoch) "
                        "pair is scored on a small split. The learning rate and batch "
                        "size are those of the run.")
    p.add_argument("--dp-bn-mode", type=str, default="public_frozen",
                   choices=["public_frozen", "public_trainable", "init_frozen"],
                   help="How BatchNorm is handled under DP. The running statistics are "
                        "frozen in every mode. 'public_frozen' (default, the published "
                        "EEGNet arm): statistics from the public split, affine pinned at "
                        "its initial (1,0) and never trained. 'public_trainable': same "
                        "statistics, but the affine is TRAINABLE and inside the DP scope, "
                        "so it learns from clipped-and-noised gradients -- measures what "
                        "pinning the affine costs. 'init_frozen': no public data at all, "
                        "statistics at (0,1) and affine at (1,0), so BN is ~the identity "
                        "-- measures what the public split buys. No-op for SPDNet.")
    p.add_argument("--dp-warmup-source", type=str, default="val",
                   choices=["train", "val", "test"],
                   help="Split used as PUBLIC calibration data: the clip constant C "
                        "and the frozen BatchNorm statistics are measured on it. "
                        "'val' keeps both off the private training records; 'train' "
                        "voids that part of the guarantee.")
    p.add_argument("--dp-accountant-h", type=float, default=0.01,
                   help="Privacy-loss lattice spacing. Refined internally to "
                        "min(h, mu0/40): the discretisation slack is O(h) PER STEP and "
                        "accumulates over the composition. Leave at 0.01.")
    p.add_argument("--spdnet-federation-mode", type=str, default="full",
                   choices=["full", "bimap_only"],
                   help="'full': BiMap + classifier are federated and both are inside "
                        "the DP scope. 'bimap_only': the head is local (implies "
                        "--local-fc) and is excluded from DP.")

    # -- misc / output ---------------------------------------------------------
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--experiment-name", type=str, default="federated")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--save-root", type=str, default="./experiments")
    p.add_argument("--save-dir", type=str, default=None,
                   help="Explicit output dir; default <save-root>/<experiment>/<run-name>.")
    return p


def main():
    p = _build_arg_parser()
    args = p.parse_args()

    if (args.dataset is None) == (args.synthetic_clients is None):
        p.error("provide exactly one of --dataset or --synthetic-clients")
    is_syn = args.synthetic_clients is not None

    if not is_syn and args.subjects is None:
        from data.registry import get_subjects
        args.subjects = get_subjects(args.dataset)
    subjects = [] if is_syn else args.subjects

    src = "synthetic" if is_syn else args.dataset
    if args.run_name is None:
        args.run_name = f"{args.model}_{args.aggregation}_{src}_seed{args.seed}"
    save_dir = args.save_dir or os.path.join(
        args.save_root, args.experiment_name, args.run_name)

    data_type = "raw" if args.model == "eegnet" else ("spd" if is_syn else "covariance")

    config = FLConfig(
        experiment_name=args.experiment_name, run_name=args.run_name,
        dataset=src, subjects=subjects, data_type=data_type, task=args.task,
        cov_estimator=args.cov_estimator, cov_shrinkage=args.cov_shrinkage,
        cov_regularization=args.cov_regularization,
        model_type=args.model,
        spdnet_hidden_dim=args.hidden_dim,
        spdnet_use_batch_norm=args.use_batch_norm,
        spdnet_epsilon=args.epsilon,
        spdnet_trace_normalize=args.trace_normalize,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lr_schedule=args.lr_schedule, lr_min=args.lr_min,
        lr_plateau_patience=args.lr_plateau_patience,
        lr_plateau_factor=args.lr_plateau_factor,
        early_stop_patience=args.early_stop_patience,
        selection_metric=args.selection_metric,
        fl_local_only=args.local_only,
        fl_local_trunk=args.local_trunk,
        resample=args.resample,
        seed=args.seed, data_split_seed=args.seed,
        device=args.device, save_root=args.save_root,
        val_size=args.local_val_size, test_size=args.local_test_size,
        fl_aggregation=args.aggregation,
        fl_subjects_per_client=args.subjects_per_client,
        fl_rounds=args.rounds, fl_local_epochs=args.local_epochs,
        fl_client_fraction=args.client_fraction,
        fl_weight_by_samples=args.weight_by_samples,
        fl_local_fc=args.local_fc,
        dp_enabled=args.dp_enabled,
        dp_target_eps=args.dp_target_eps,
        dp_target_delta=args.dp_target_delta,
        dp_clip_C=args.dp_clip_C,
        dp_sigma_override=args.dp_sigma_override,
        dp_accounting=args.dp_accounting,
        report_rule=args.report,
        dp_warmup_source=args.dp_warmup_source,
        dp_bn_mode=args.dp_bn_mode,
        local_fc_mode=args.local_fc_mode,
        fl_freeze_trunk=args.freeze_trunk,
        fl_max_train_per_client=args.max_train_per_client,
        fl_train_fraction_per_client=args.train_fraction_per_client,
        spdnet_hidden_dims=args.hidden_dims,
        spdnet_epsilons=args.epsilons,
        spdnet_track_clipping=args.track_clipping,
        spdnet_allow_flat_epsilons=args.allow_flat_epsilons,
        local_fc_epoch_grid=args.local_fc_epoch_grid,
        local_fc_selection=args.local_fc_selection,
        local_fc_weight_decays=args.local_fc_weight_decays,
        eegnet_norm_type=args.eegnet_norm_type,
        eegnet_norm_scope=args.eegnet_norm_scope,
        eegnet_norm_groups=args.eegnet_norm_groups,
        dp_accountant_h=args.dp_accountant_h,
        spdnet_federation_mode=args.spdnet_federation_mode,
    )

    run_federated_experiment(config, src, subjects, save_dir,
                             synthetic_clients=args.synthetic_clients)


if __name__ == "__main__":
    main()