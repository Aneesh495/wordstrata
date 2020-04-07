# STUDY_10: 3-Seed Sequence Forecasting, Calibration, and 22-Config Ablations

- **Run ID**: `study-full`
- **Executable Commit**: `f6dfca23c424206fc7abae558869731362e4c55d`
- **Profile**: `full`
- **Corpora Evaluated**: `eng-gb-2020, eng-us-2020, eng-2020, eng-fiction-2020, us-inaugural, us-state-union, brown-1961, openalex-en`

## Underlying Raw Evidence Snapshot

```json
{
  "sample_count": 15452,
  "ablations_summary": [
    {
      "name": "primary_conv1d_seed101",
      "param_l2_delta": 9.060338278297047,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9183430956337398,
        "auprc": 0.7693867054997228,
        "brier_raw": 0.09824427464941579,
        "brier_calibrated": 0.09647892014339544,
        "ece_calibrated": 0.06003859113436442,
        "accuracy": 0.8686274509803922,
        "rmse_delta_log": 0.280121592711774
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8711850598632882,
        "auprc": 0.8317150291427875,
        "brier_raw": 0.15003098818421906,
        "brier_calibrated": 0.1503729678144556,
        "ece_calibrated": 0.060571341089641045,
        "accuracy": 0.7839972527472527,
        "rmse_delta_log": 0.30448770153046434
      }
    },
    {
      "name": "primary_conv1d_seed202",
      "param_l2_delta": 9.235337316287353,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9147008650815119,
        "auprc": 0.762379486582271,
        "brier_raw": 0.09813613427527326,
        "brier_calibrated": 0.09460581340299647,
        "ece_calibrated": 0.04296667479328933,
        "accuracy": 0.8715686274509804,
        "rmse_delta_log": 0.2769033319838573
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8779519653216963,
        "auprc": 0.8446143625075682,
        "brier_raw": 0.14655266851081655,
        "brier_calibrated": 0.14950689200204328,
        "ece_calibrated": 0.07595026042015289,
        "accuracy": 0.7864010989010989,
        "rmse_delta_log": 0.29904967560272244
      }
    },
    {
      "name": "primary_conv1d_seed303",
      "param_l2_delta": 9.41725058661652,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9115582508460354,
        "auprc": 0.7608696965818497,
        "brier_raw": 0.10204107327428384,
        "brier_calibrated": 0.09780106498622221,
        "ece_calibrated": 0.04996711438392155,
        "accuracy": 0.859313725490196,
        "rmse_delta_log": 0.2634679325870833
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8777497260946318,
        "auprc": 0.8415256770050151,
        "brier_raw": 0.14667827759125554,
        "brier_calibrated": 0.1484544116288847,
        "ece_calibrated": 0.06929881319599268,
        "accuracy": 0.7836538461538461,
        "rmse_delta_log": 0.29700482282321977
      }
    },
    {
      "name": "arch_mlp_seed101",
      "param_l2_delta": 9.323049713348167,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9194913850689249,
        "auprc": 0.7817698037981777,
        "brier_raw": 0.09440376989997869,
        "brier_calibrated": 0.09240822649237608,
        "ece_calibrated": 0.05075994908496679,
        "accuracy": 0.8808823529411764,
        "rmse_delta_log": 0.28002228324816647
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8763454990085985,
        "auprc": 0.835999220409113,
        "brier_raw": 0.1457126222367056,
        "brier_calibrated": 0.1468056052789181,
        "ece_calibrated": 0.06120641630744811,
        "accuracy": 0.7874313186813187,
        "rmse_delta_log": 0.3084243227975132
      }
    },
    {
      "name": "arch_mlp_seed202",
      "param_l2_delta": 9.618870068958401,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9145435273464025,
        "auprc": 0.762207551814395,
        "brier_raw": 0.09989142093025132,
        "brier_calibrated": 0.09681290911724869,
        "ece_calibrated": 0.055527694200436226,
        "accuracy": 0.8681372549019608,
        "rmse_delta_log": 0.27322300397331617
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8748153493849591,
        "auprc": 0.8409418901573111,
        "brier_raw": 0.14954319717135522,
        "brier_calibrated": 0.1492261156599955,
        "ece_calibrated": 0.06641294673899435,
        "accuracy": 0.7771291208791209,
        "rmse_delta_log": 0.2979103376139006
      }
    },
    {
      "name": "arch_mlp_seed303",
      "param_l2_delta": 9.186103456505784,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9111745675972596,
        "auprc": 0.7640005259008116,
        "brier_raw": 0.0988892159127348,
        "brier_calibrated": 0.09577608950456316,
        "ece_calibrated": 0.04219195547075043,
        "accuracy": 0.8686274509803922,
        "rmse_delta_log": 0.2865188857808088
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8770905406894355,
        "auprc": 0.8458564149418363,
        "brier_raw": 0.14581623054221107,
        "brier_calibrated": 0.14702115638903976,
        "ece_calibrated": 0.06472397219495885,
        "accuracy": 0.7850274725274725,
        "rmse_delta_log": 0.29514175979205404
      }
    },
    {
      "name": "arch_logistic_seed101",
      "param_l2_delta": 2.6093545991469393,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9173190201999569,
        "auprc": 0.770933425254611,
        "brier_raw": 0.09717419712942513,
        "brier_calibrated": 0.09760255214407929,
        "ece_calibrated": 0.06253504037083933,
        "accuracy": 0.8676470588235294,
        "rmse_delta_log": 0.26373038340096044
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8749293474398374,
        "auprc": 0.8180266411817707,
        "brier_raw": 0.14663748590226128,
        "brier_calibrated": 0.14477676420222246,
        "ece_calibrated": 0.05259686909730941,
        "accuracy": 0.8008241758241759,
        "rmse_delta_log": 0.27571605126069776
      }
    },
    {
      "name": "arch_logistic_seed202",
      "param_l2_delta": 2.6649468509437875,
      "temporal_holdout": {
        "split_name": "temporal_holdout",
        "n_samples": 2040,
        "positive_rate": 0.22450980392156863,
        "auroc": 0.9170664517304391,
        "auprc": 0.7705793943816843,
        "brier_raw": 0.09729793599377255,
        "brier_calibrated": 0.09771459290527983,
        "ece_calibrated": 0.06288558613149359,
        "accuracy": 0.8676470588235294,
        "rmse_delta_log": 0.2627367656425835
      },
      "family_holdout": {
        "split_name": "family_holdout",
        "n_samples": 2912,
        "positive_rate": 0.44745879120879123,
        "auroc": 0.8745582575373463,
        "auprc": 0.8172254492197647,
        "brier_raw": 0.1467428552589762,
        "brier_calibrated": 0.1451007038688672,
        "ece_calibrated": 0.05444035830246396,
        "accuracy": 0.8008241758241759,
        "rmse_delta_log": 0.2755621798125741
      }
    },
    {
      "name": "arch_logistic_seed303",
      "param_l
```
