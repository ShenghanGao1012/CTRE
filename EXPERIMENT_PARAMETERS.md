# Experiment Parameters

## Evaluation

| Dataset | Task | Final folds | Ablation |
|---|---:|---:|---:|
| CT Slice Localization | Regression | 5 | No |
| BlogFeedback | Regression | 5 | No |
| Ames Housing | Regression | 5 | Yes |
| California Housing | Regression | 10 | No |
| Superconductivity | Regression | 3 | Yes |
| ISOLET | Classification | 10 | No |
| HAR | Classification | 5 | Yes |
| Internet Advertisements | Classification | 3 | No |
| KDDCup09 Churn | Classification | 3 | No |
| APS Failure | Classification | 5 | No |
| Gas Sensor Drift | Classification | 5 | No |

Final seeds are `42, 52, 62, 72, 82, 92, 102, 112, 122, 132`, truncated to the requested number of folds.

## CTRE Search

| Stage | Members | Pretraining epochs | Base epochs | Candidates |
|---|---:|---:|---:|---:|
| Screen | 3 | 15 | 15 | 20 Optuna trials |
| Refine | 5 | 30 | 30 | Best 5 screen candidates |
| Full | Dataset default | Dataset default | Dataset default | Best 2 refine candidates |

`token_dim/n_heads`: California Housing `{2/1, 4/1, 8/2}`; Internet Advertisements `{2/1, 4/1, 6/2, 8/2}`; all other paper datasets `{2/1, 4/1, 6/2, 8/2, 16/4}`.

`n_layers`: `{1, 2}`, except California Housing `{1, 2, 3}`.

`mask_ratio`: `{0.15, 0.30, 0.45}`; `lambda_con`: `{0.1, 0.5, 1.0}`; `grouping_eta`: `{0.1, 0.3, 0.5}`; `lambda_reuse`: `{0.3, 0.5, 0.7}`; `lr_pretrain`: `{0.0005, 0.001, 0.003}`; `lr_base`: `{0.0005, 0.001, 0.003}`; `base_learner_hidden`: `{64, 128, 256}`.

Dataset-specific `group_size`: CT Slice Localization and ISOLET `{16, 24, 32}`; BlogFeedback `{8, 16, 24, 32}`; Ames Housing `{4, 8, 12, 16}`; California Housing `{2, 4}`; Superconductivity and Gas Sensor Drift `{4, 8, 16, 24}`; HAR `{16, 24, 32}`; Internet Advertisements `{16, 24, 32, 48}`; KDDCup09 Churn and APS Failure `{8, 16, 24, 32}`.

## Baseline Search

Logistic Regression and Ridge use exhaustive grids over `{0.01, 0.1, 1, 10, 100}`. Random Forest and Extra Trees use 12 random trials over `n_estimators={100,200,300,500}`, `max_depth={None,5,10,20}`, and `min_samples_leaf={1,2,4,8}`. All other baselines use 20 Optuna trials with a per-model default time budget of 300 seconds.

XGBoost: `n_estimators=[100,1000]`, `learning_rate=[0.01,0.3]` log scale, `max_depth=[3,9]`, `subsample=[0.5,1]`, `colsample_bytree=[0.5,1]`, `min_child_weight=[1,10]`.

LightGBM: `n_estimators=[100,1000]`, `learning_rate=[0.01,0.3]` log scale, `num_leaves=[15,255]`, `min_child_samples=[5,100]`, `subsample=[0.5,1]`.

CatBoost: `iterations=[100,1000]`, `learning_rate=[0.01,0.3]` log scale, `depth=[3,10]`.

MLP and ResNet: `hidden_dim={64,128,256,512}`, `n_layers=[1,3]`, `dropout=[0,0.4]`, `lr=[0.0001,0.003]` log scale.

TabM: `d_block={128,256,512}`, `n_blocks=[2,4]`, `dropout=[0,0.3]`, `lr=[0.0003,0.003]` log scale, `d_embedding={8,16}`.

GRANDE: `depth=[4,6]`, `n_estimators={256,512,1024}`, `learning_rate_weights=[0.0003,0.003]` log scale, `learning_rate_index=[0.003,0.03]` log scale, `dropout=[0,0.3]`, `selected_variables=[0.5,1]`, maximum 100 epochs.

## Selected Parameters

### CT Slice Localization

| Method | Selected parameters |
|---|---|
| Ridge | `alpha=100.0` |
| Random Forest | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| Extra Trees | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=2` |
| HistGradientBoosting | `learning_rate=0.19518251847161502`; `max_depth=20`; `min_samples_leaf=76`; `l2_regularization=0.8869262267040399` |
| XGBoost | `n_estimators=384`; `learning_rate=0.03445441737078129`; `max_depth=6`; `subsample=0.7193007567311602`; `colsample_bytree=0.9941869190296131`; `min_child_weight=2` |
| LightGBM | `n_estimators=981`; `learning_rate=0.15151446654565384`; `num_leaves=126`; `min_child_samples=79`; `subsample=0.5591372129344666` |
| CatBoost | `iterations=594`; `learning_rate=0.11387317092169064`; `depth=7` |
| MLP | `hidden_dim=256`; `n_layers=3`; `dropout=0.30048143096128205`; `lr=0.0015317690935598121` |
| ResNet | `hidden_dim=512`; `n_layers=3`; `dropout=0.39064654229683854`; `lr=0.0016585927786172793` |
| TabM | `d_block=256`; `n_blocks=3`; `dropout=0.1`; `lr=0.002`; `d_embedding=16` |
| GRANDE | `depth=6`; `n_estimators=512`; `learning_rate_weights=0.0011095983846308643`; `learning_rate_index=0.025276555603296325`; `dropout=0.021310817459366083`; `selected_variables=0.5435646498507704` |
| CTRE | `n_members=8`; `pretrain_epochs=60`; `ensemble_base_epochs=50`; `n_layers=2`; `mask_ratio=0.45`; `lambda_con=1.0`; `group_size=32`; `grouping_eta=0.3`; `lambda_reuse=0.7`; `lr_pretrain=0.003`; `lr_base=0.003`; `base_learner_hidden=64`; `token_dim=16`; `n_heads=4` |

### BlogFeedback

| Method | Selected parameters |
|---|---|
| Ridge | `alpha=100.0` |
| Random Forest | `n_estimators=200`; `max_depth=None`; `min_samples_leaf=8` |
| Extra Trees | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=4` |
| HistGradientBoosting | `learning_rate=0.0646642271741456`; `max_depth=None`; `min_samples_leaf=68`; `l2_regularization=0.015414734761917091` |
| XGBoost | `n_estimators=384`; `learning_rate=0.03445441737078129`; `max_depth=6`; `subsample=0.7193007567311602`; `colsample_bytree=0.9941869190296131`; `min_child_weight=2` |
| LightGBM | `n_estimators=704`; `learning_rate=0.020453166444527108`; `num_leaves=46`; `min_child_samples=35`; `subsample=0.6818553854713113` |
| CatBoost | `iterations=590`; `learning_rate=0.042246380742484616`; `depth=8` |
| MLP | `hidden_dim=128`; `n_layers=2`; `dropout=0.22721782443757294`; `lr=0.002329262676497441` |
| ResNet | `hidden_dim=128`; `n_layers=2`; `dropout=0.22721782443757294`; `lr=0.002329262676497441` |
| TabM | `d_block=256`; `n_blocks=3`; `dropout=0.1`; `lr=0.002`; `d_embedding=16` |
| GRANDE | `depth=5`; `n_estimators=256`; `learning_rate_weights=0.0007957489130278428`; `learning_rate_index=0.01327441429257491`; `dropout=0.13127616337880774`; `selected_variables=0.9458865003910399` |
| CTRE | `n_members=5`; `pretrain_epochs=30`; `ensemble_base_epochs=30`; `n_layers=2`; `mask_ratio=0.15`; `lambda_con=0.5`; `group_size=24`; `grouping_eta=0.1`; `lambda_reuse=0.5`; `lr_pretrain=0.003`; `lr_base=0.003`; `base_learner_hidden=256`; `token_dim=16`; `n_heads=4` |

### Ames Housing

| Method | Selected parameters |
|---|---|
| Ridge | `alpha=100.0` |
| Random Forest | `n_estimators=100`; `max_depth=20`; `min_samples_leaf=2` |
| Extra Trees | `n_estimators=100`; `max_depth=20`; `min_samples_leaf=2` |
| HistGradientBoosting | `learning_rate=0.15151446654565384`; `max_depth=5`; `min_samples_leaf=23`; `l2_regularization=5.2886470609710825` |
| XGBoost | `n_estimators=1000`; `learning_rate=0.02891333668785406`; `max_depth=5`; `subsample=0.6192138690280765`; `colsample_bytree=0.7781016717198942`; `min_child_weight=4` |
| LightGBM | `n_estimators=957`; `learning_rate=0.2792254934243015`; `num_leaves=20`; `min_child_samples=6`; `subsample=0.9746400719702609` |
| CatBoost | `iterations=293`; `learning_rate=0.07589055692856873`; `depth=3` |
| MLP | `hidden_dim=512`; `n_layers=3`; `dropout=0.15014815489366345`; `lr=0.0029117128214754162` |
| ResNet | `hidden_dim=128`; `n_layers=2`; `dropout=0.2651024245515427`; `lr=0.0007015467329249244` |
| TabM | `d_block=128`; `n_blocks=4`; `dropout=0.08937991896335469`; `lr=0.0016199759249325594`; `d_embedding=16` |
| GRANDE | `depth=4`; `n_estimators=512`; `learning_rate_weights=0.0029207547575534638`; `learning_rate_index=0.0037946005512264837`; `dropout=0.0626630268284504`; `selected_variables=0.5806547589424982` |
| CTRE | `n_members=8`; `pretrain_epochs=75`; `ensemble_base_epochs=50`; `n_layers=2`; `mask_ratio=0.15`; `lambda_con=0.5`; `group_size=4`; `grouping_eta=0.1`; `lambda_reuse=0.5`; `lr_pretrain=0.003`; `lr_base=0.003`; `base_learner_hidden=256`; `token_dim=16`; `n_heads=4` |

### California Housing

| Method | Selected parameters |
|---|---|
| Ridge | `alpha=0.01` |
| Random Forest | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=2` |
| Extra Trees | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| HistGradientBoosting | `learning_rate=0.20761410420015303`; `max_depth=None`; `min_samples_leaf=61`; `l2_regularization=4.246031301768208` |
| XGBoost | `n_estimators=873`; `learning_rate=0.04956945010636164`; `max_depth=8`; `subsample=0.9664778559270462`; `colsample_bytree=0.6072236151432912`; `min_child_weight=4` |
| LightGBM | `n_estimators=459`; `learning_rate=0.03321113944003033`; `num_leaves=77`; `min_child_samples=7`; `subsample=0.8219298159000431` |
| CatBoost | `iterations=995`; `learning_rate=0.14864729486444478`; `depth=8` |
| MLP | `hidden_dim=512`; `n_layers=3`; `dropout=0.10455822217696548`; `lr=0.0003178431514452663` |
| ResNet | `hidden_dim=64`; `n_layers=3`; `dropout=0.007054985481346674`; `lr=0.0006511928604288724` |
| TabM | `d_block=256`; `n_blocks=4`; `dropout=0.15655449652502149`; `lr=0.0007794409066399025`; `d_embedding=16` |
| GRANDE | `depth=5`; `n_estimators=256`; `learning_rate_weights=0.0007957489130278428`; `learning_rate_index=0.01327441429257491`; `dropout=0.13127616337880774`; `selected_variables=0.9458865003910399` |
| CTRE | `n_members=8`; `pretrain_epochs=75`; `ensemble_base_epochs=50`; `n_layers=3`; `mask_ratio=0.3`; `lambda_con=1.0`; `group_size=2`; `grouping_eta=0.3`; `lambda_reuse=0.3`; `lr_pretrain=0.003`; `lr_base=0.003`; `base_learner_hidden=256`; `token_dim=16`; `n_heads=4` |

### Superconductivity

| Method | Selected parameters |
|---|---|
| Ridge | `alpha=0.01` |
| Random Forest | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=2` |
| Extra Trees | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=2` |
| HistGradientBoosting | `learning_rate=0.2537595259629747`; `max_depth=None`; `min_samples_leaf=51`; `l2_regularization=0.5168589692936665` |
| XGBoost | `n_estimators=893`; `learning_rate=0.022170593144860466`; `max_depth=8`; `subsample=0.9406523566889742`; `colsample_bytree=0.6682163783431236`; `min_child_weight=6` |
| LightGBM | `n_estimators=832`; `learning_rate=0.06407737868925525`; `num_leaves=82`; `min_child_samples=67`; `subsample=0.6104706813687488` |
| CatBoost | `iterations=494`; `learning_rate=0.20761410420015303`; `depth=10` |
| MLP | `hidden_dim=256`; `n_layers=3`; `dropout=0.0035363179197739174`; `lr=0.001602551164316341` |
| ResNet | `hidden_dim=512`; `n_layers=3`; `dropout=0.10455822217696548`; `lr=0.0002816000015229887` |
| TabM | `d_block=256`; `n_blocks=4`; `dropout=0.006230650430080142`; `lr=0.0007437747735192629`; `d_embedding=16` |
| GRANDE | `depth=6`; `n_estimators=512`; `learning_rate_weights=0.0011095983846308643`; `learning_rate_index=0.025276555603296325`; `dropout=0.021310817459366083`; `selected_variables=0.5435646498507704` |
| CTRE | `n_members=8`; `pretrain_epochs=60`; `ensemble_base_epochs=50`; `n_layers=1`; `mask_ratio=0.45`; `lambda_con=0.1`; `group_size=16`; `grouping_eta=0.1`; `lambda_reuse=0.7`; `lr_pretrain=0.003`; `lr_base=0.003`; `base_learner_hidden=128`; `token_dim=8`; `n_heads=2` |

### ISOLET

| Method | Selected parameters |
|---|---|
| Logistic Regression | `C=0.01` |
| Random Forest | `n_estimators=100`; `max_depth=20`; `min_samples_leaf=4` |
| Extra Trees | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=4` |
| HistGradientBoosting | `learning_rate=0.0921977216689866`; `max_depth=5`; `min_samples_leaf=20`; `l2_regularization=0.19127047981511355` |
| XGBoost | `n_estimators=731`; `learning_rate=0.2780739494437203`; `max_depth=5`; `subsample=0.9833889731679984`; `colsample_bytree=0.5991104245678268`; `min_child_weight=3` |
| LightGBM | `n_estimators=676`; `learning_rate=0.01628359108363256`; `num_leaves=242`; `min_child_samples=55`; `subsample=0.7073309699952618` |
| CatBoost | `iterations=611`; `learning_rate=0.2329262676497442`; `depth=3` |
| MLP | `hidden_dim=128`; `n_layers=2`; `dropout=0.22721782443757294`; `lr=0.002329262676497441` |
| ResNet | `hidden_dim=512`; `n_layers=2`; `dropout=0.2273735795474594`; `lr=0.00010659941309425501` |
| TabM | `d_block=256`; `n_blocks=3`; `dropout=0.1270964398016714`; `lr=0.0013274414292574908`; `d_embedding=16` |
| GRANDE | `depth=6`; `n_estimators=512`; `learning_rate_weights=0.0011095983846308643`; `learning_rate_index=0.025276555603296325`; `dropout=0.021310817459366083`; `selected_variables=0.5435646498507704` |
| CTRE | `n_members=8`; `pretrain_epochs=60`; `ensemble_base_epochs=60`; `n_layers=2`; `mask_ratio=0.45`; `lambda_con=1.0`; `group_size=24`; `grouping_eta=0.1`; `lambda_reuse=0.5`; `lr_pretrain=0.003`; `lr_base=0.003`; `base_learner_hidden=256`; `token_dim=16`; `n_heads=4` |

### HAR

| Method | Selected parameters |
|---|---|
| Logistic Regression | `C=10.0` |
| Random Forest | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=2` |
| Extra Trees | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=4` |
| HistGradientBoosting | `learning_rate=0.20513385690641958`; `max_depth=20`; `min_samples_leaf=99`; `l2_regularization=0.046296015294365125` |
| XGBoost | `n_estimators=947`; `learning_rate=0.03732841694057517`; `max_depth=5`; `subsample=0.5100229215872224`; `colsample_bytree=0.9774369931244853`; `min_child_weight=1` |
| LightGBM | `n_estimators=594`; `learning_rate=0.11387317092169064`; `num_leaves=160`; `min_child_samples=57`; `subsample=0.7118273996694524` |
| CatBoost | `iterations=441`; `learning_rate=0.28901872110769883`; `depth=5` |
| MLP | `hidden_dim=128`; `n_layers=2`; `dropout=0.25835764522666244`; `lr=0.0004429649570464295` |
| ResNet | `hidden_dim=64`; `n_layers=1`; `dropout=0.05157051906194132`; `lr=0.0002923653641656045` |
| TabM | `d_block=128`; `n_blocks=4`; `dropout=0.24469458418362888`; `lr=0.0008390814219850309`; `d_embedding=16` |
| GRANDE | `depth=6`; `n_estimators=512`; `learning_rate_weights=0.0011095983846308643`; `learning_rate_index=0.025276555603296325`; `dropout=0.021310817459366083`; `selected_variables=0.5435646498507704` |
| CTRE | `n_members=8`; `pretrain_epochs=60`; `ensemble_base_epochs=60`; `n_layers=1`; `mask_ratio=0.15`; `lambda_con=1.0`; `group_size=32`; `grouping_eta=0.1`; `lambda_reuse=0.5`; `lr_pretrain=0.003`; `lr_base=0.001`; `base_learner_hidden=256`; `token_dim=6`; `n_heads=2` |

### Internet Advertisements

| Method | Selected parameters |
|---|---|
| Logistic Regression | `C=1.0` |
| Random Forest | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| Extra Trees | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| HistGradientBoosting | `learning_rate=0.1314939097918023`; `max_depth=None`; `min_samples_leaf=10`; `l2_regularization=0.001445486317377356` |
| XGBoost | `n_estimators=759`; `learning_rate=0.07257468017372767`; `max_depth=8`; `subsample=0.9538548455601565`; `colsample_bytree=0.6306305708148688`; `min_child_weight=1` |
| LightGBM | `n_estimators=423`; `learning_rate=0.04421291893432151`; `num_leaves=183`; `min_child_samples=10`; `subsample=0.8333833577228338` |
| CatBoost | `iterations=494`; `learning_rate=0.20761410420015303`; `depth=10` |
| MLP | `hidden_dim=128`; `n_layers=3`; `dropout=0.25860757857225036`; `lr=0.0009607783270962172` |
| ResNet | `hidden_dim=256`; `n_layers=1`; `dropout=0.16975929985923321`; `lr=0.0013466392430610604` |
| TabM | `d_block=256`; `n_blocks=4`; `dropout=0.2935855026698292`; `lr=0.001889208186938091`; `d_embedding=16` |
| GRANDE | `depth=4`; `n_estimators=1024`; `learning_rate_weights=0.0028558776451619457`; `learning_rate_index=0.018892081869380906`; `dropout=0.13844380867587955`; `selected_variables=0.8902645881432277` |
| CTRE | `n_members=8`; `pretrain_epochs=60`; `ensemble_base_epochs=60`; `n_layers=1`; `mask_ratio=0.15`; `lambda_con=0.5`; `group_size=48`; `grouping_eta=0.3`; `lambda_reuse=0.3`; `lr_pretrain=0.0005`; `lr_base=0.0005`; `base_learner_hidden=64`; `token_dim=8`; `n_heads=2` |

### KDDCup09 Churn

| Method | Selected parameters |
|---|---|
| Logistic Regression | `C=0.01` |
| Random Forest | `n_estimators=100`; `max_depth=20`; `min_samples_leaf=2` |
| Extra Trees | `n_estimators=100`; `max_depth=20`; `min_samples_leaf=2` |
| HistGradientBoosting | `learning_rate=0.2991999458627152`; `max_depth=20`; `min_samples_leaf=10`; `l2_regularization=0.36454407703204367` |
| XGBoost | `n_estimators=871`; `learning_rate=0.28899613908745414`; `max_depth=5`; `subsample=0.5888582177532716`; `colsample_bytree=0.5556392789217606`; `min_child_weight=9` |
| LightGBM | `n_estimators=676`; `learning_rate=0.01628359108363256`; `num_leaves=242`; `min_child_samples=55`; `subsample=0.7073309699952618` |
| CatBoost | `iterations=594`; `learning_rate=0.11387317092169064`; `depth=7` |
| MLP | `hidden_dim=512`; `n_layers=3`; `dropout=0.14380316022951442`; `lr=0.00044212918934321497` |
| ResNet | `hidden_dim=128`; `n_layers=2`; `dropout=0.25835764522666244`; `lr=0.0004429649570464295` |
| TabM | `d_block=256`; `n_blocks=3`; `dropout=0.1270964398016714`; `lr=0.0013274414292574908`; `d_embedding=16` |
| GRANDE | `depth=5`; `n_estimators=256`; `learning_rate_weights=0.0007957489130278428`; `learning_rate_index=0.01327441429257491`; `dropout=0.13127616337880774`; `selected_variables=0.9458865003910399` |
| CTRE | `n_members=3`; `pretrain_epochs=15`; `ensemble_base_epochs=15`; `n_layers=2`; `mask_ratio=0.15`; `lambda_con=0.1`; `group_size=8`; `grouping_eta=0.3`; `lambda_reuse=0.7`; `lr_pretrain=0.001`; `lr_base=0.0005`; `base_learner_hidden=64`; `token_dim=6`; `n_heads=2` |

### APS Failure

| Method | Selected parameters |
|---|---|
| Logistic Regression | `C=1.0` |
| Random Forest | `n_estimators=500`; `max_depth=20`; `min_samples_leaf=2` |
| Extra Trees | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| HistGradientBoosting | `learning_rate=0.11103267310302838`; `max_depth=20`; `min_samples_leaf=44`; `l2_regularization=0.2849152317707083` |
| XGBoost | `n_estimators=690`; `learning_rate=0.1444295517545861`; `max_depth=4`; `subsample=0.6593424527744264`; `colsample_bytree=0.7813111821319516`; `min_child_weight=7` |
| LightGBM | `n_estimators=883`; `learning_rate=0.20818283134168616`; `num_leaves=80`; `min_child_samples=88`; `subsample=0.6206696856238546` |
| CatBoost | `iterations=594`; `learning_rate=0.11387317092169064`; `depth=7` |
| MLP | `hidden_dim=256`; `n_layers=2`; `dropout=0.30622606762133026`; `lr=0.00010015679606525051` |
| ResNet | `hidden_dim=128`; `n_layers=2`; `dropout=0.12835642833351882`; `lr=0.0007468595783293516` |
| TabM | `d_block=512`; `n_blocks=2`; `dropout=0.25138347224964114`; `lr=0.0003742998582237652`; `d_embedding=8` |
| GRANDE | `depth=5`; `n_estimators=256`; `learning_rate_weights=0.0007957489130278428`; `learning_rate_index=0.01327441429257491`; `dropout=0.13127616337880774`; `selected_variables=0.9458865003910399` |
| CTRE | `n_members=3`; `pretrain_epochs=15`; `ensemble_base_epochs=15`; `n_layers=1`; `mask_ratio=0.3`; `lambda_con=0.1`; `group_size=16`; `grouping_eta=0.1`; `lambda_reuse=0.3`; `lr_pretrain=0.001`; `lr_base=0.003`; `base_learner_hidden=128`; `token_dim=16`; `n_heads=4` |

### Gas Sensor Drift

| Method | Selected parameters |
|---|---|
| Logistic Regression | `C=1.0` |
| Random Forest | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| Extra Trees | `n_estimators=100`; `max_depth=None`; `min_samples_leaf=1` |
| HistGradientBoosting | `learning_rate=0.2991999458627152`; `max_depth=20`; `min_samples_leaf=38`; `l2_regularization=0.0001005317418884121` |
| XGBoost | `n_estimators=873`; `learning_rate=0.14288718683065546`; `max_depth=9`; `subsample=0.7931083106075197`; `colsample_bytree=0.8251226954841241`; `min_child_weight=4` |
| LightGBM | `n_estimators=981`; `learning_rate=0.15151446654565384`; `num_leaves=126`; `min_child_samples=79`; `subsample=0.5591372129344666` |
| CatBoost | `iterations=445`; `learning_rate=0.1477317633429356`; `depth=7` |
| MLP | `hidden_dim=512`; `n_layers=3`; `dropout=0.14380316022951442`; `lr=0.00044212918934321497` |
| ResNet | `hidden_dim=256`; `n_layers=3`; `dropout=0.010635350545998401`; `lr=0.0010983795347176929` |
| TabM | `d_block=256`; `n_blocks=3`; `dropout=0.21457195668643364`; `lr=0.001869162647127164`; `d_embedding=16` |
| GRANDE | `depth=5`; `n_estimators=256`; `learning_rate_weights=0.0007957489130278428`; `learning_rate_index=0.01327441429257491`; `dropout=0.13127616337880774`; `selected_variables=0.9458865003910399` |
| CTRE | `n_members=5`; `pretrain_epochs=30`; `ensemble_base_epochs=30`; `n_layers=1`; `mask_ratio=0.3`; `lambda_con=1.0`; `group_size=8`; `grouping_eta=0.1`; `lambda_reuse=0.5`; `lr_pretrain=0.001`; `lr_base=0.003`; `base_learner_hidden=256`; `token_dim=8`; `n_heads=2` |
