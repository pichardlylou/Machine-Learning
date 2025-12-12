"""
Étape 3 – Amélioration de la solution

Optimisation des modèles, validation plus robuste, recherche d’hyperparamètres simplifiée, 
modèles finalisés, ensemble learning et comparaison complète.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score


def run_step3(X_train_scaled,
              X_test_scaled,
              y_train,
              y_test,
              evaluate_model,
              evaluate_model_multi,
              comparison_df):

    dataset_name = "TUM RGB-D Dataset - freiburg1_xyz (preprocessed features)"
    print("\nUsing dataset:", dataset_name)

    print("Etape 3 - IMPROVING THE STANDARD SOLUTION")

    # 1) Internal validation split INSIDE the training set (temporal)
    # Découpage du jeu d’entraînement en sous-ensemble entraînement/validation pour évaluer les hyperparamètres.

    n_train = X_train_scaled.shape[0]
    val_start = int(n_train * 0.8)

    X_train_sub = X_train_scaled[:val_start]
    y_train_sub = y_train.iloc[:val_start]

    X_val = X_train_scaled[val_start:]
    y_val = y_train.iloc[val_start:]

    print(f"\nInternal training set:  {X_train_sub.shape[0]} samples")
    print(f"Internal validation set: {X_val.shape[0]} samples")

    # 2) Simple hyperparameter tuning pour Random Forest
    # Test de plusieurs combinaisons simples (n_estimators, max_depth).
    # Sélection du meilleur modèle selon le R² validation.

    print("STEP 3.1 - RANDOM FOREST: SIMPLE HYPERPARAMETER SEARCH")

    # 1) Modèle Random Forest final
    # Entraînement du modèle optimisé sur l’ensemble du training set.
    # Évaluation globale et détaillée (tx, ty, tz).

    rf_param_grid = [
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 15},
        {"n_estimators": 300, "max_depth": 15},
    ]

    best_rf_params = None
    best_rf_val_r2 = -np.inf

    for params in rf_param_grid:
        print(
            f"\nTesting RF params: n_estimators={params['n_estimators']}, "
            f"max_depth={params['max_depth']}"
        )

        rf_tmp = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

        rf_tmp.fit(X_train_sub, y_train_sub)
        y_val_pred_tmp = rf_tmp.predict(X_val)

        val_r2 = r2_score(y_val, y_val_pred_tmp, multioutput="variance_weighted")
        print(f"Validation R²: {val_r2:.4f}")

        if val_r2 > best_rf_val_r2:
            best_rf_val_r2 = val_r2
            best_rf_params = params

    print("\nBest RF params found:")
    print(best_rf_params)
    print(f"Best validation R² (RF): {best_rf_val_r2:.4f}")

    rf_tuned = RandomForestRegressor(
        n_estimators=best_rf_params["n_estimators"],
        max_depth=best_rf_params["max_depth"],
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_tuned.fit(X_train_scaled, y_train)

    y_pred_rf_tuned_train = rf_tuned.predict(X_train_scaled)
    y_pred_rf_tuned_test = rf_tuned.predict(X_test_scaled)

    print("\n--- FINAL TUNED RANDOM FOREST ---")
    rf_tuned_train_metrics = evaluate_model(
        "Random Forest (tuned) - Train", y_train, y_pred_rf_tuned_train
    )
    rf_tuned_test_metrics = evaluate_model(
        "Random Forest (tuned) - Test", y_test, y_pred_rf_tuned_test
    )

    # détails tx, ty, tz
    evaluate_model_multi("Random Forest (tuned) - Train", y_train, y_pred_rf_tuned_train)
    evaluate_model_multi("Random Forest (tuned) - Test",  y_test,  y_pred_rf_tuned_test)

    # 2) Simple hyperparameter tuning pour Gradient Boosting
    # Exploration dirigée des hyperparamètres (learning_rate, n_estimators, max_depth).
    # Choix basé sur la validation interne.

    gb_tuned_train_metrics = evaluate_model(
        "Gradient Boosting (tuned) - Train", y_train, y_pred_gb_tuned_train
    )
    gb_tuned_test_metrics = evaluate_model(
        "Gradient Boosting (tuned) - Test", y_test, y_pred_gb_tuned_test
    )

    # détails tx, ty, tz
    evaluate_model_multi("Gradient Boosting (tuned) - Train", y_train, y_pred_gb_tuned_train)
    evaluate_model_multi("Gradient Boosting (tuned) - Test",  y_test,  y_pred_gb_tuned_test)

    
    print("STEP 3.2 - GRADIENT BOOSTING: SIMPLE HYPERPARAMETER SEARCH")

    # 1) Entraînement du modèle sélectionné et évaluation détaillée.
 

    gb_param_grid = [
        {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 3},
        {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 3},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 5},
    ]

    best_gb_params = None
    best_gb_val_r2 = -np.inf

    for params in gb_param_grid:
        print(
            f"\nTesting GB params: n_estimators={params['n_estimators']}, "
            f"learning_rate={params['learning_rate']}, max_depth={params['max_depth']}"
        )

        gb_base_tmp = GradientBoostingRegressor(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
        )

        gb_tmp = MultiOutputRegressor(gb_base_tmp)
        gb_tmp.fit(X_train_sub, y_train_sub)

        y_val_pred_tmp = gb_tmp.predict(X_val)
        val_r2 = r2_score(y_val, y_val_pred_tmp, multioutput="variance_weighted")
        print(f"Validation R²: {val_r2:.4f}")

        if val_r2 > best_gb_val_r2:
            best_gb_val_r2 = val_r2
            best_gb_params = params

    print("\nBest GB params found:")
    print(best_gb_params)
    print(f"Best validation R² (GB): {best_gb_val_r2:.4f}")

    # Train final tuned GB sur tout le train
    gb_base_tuned = GradientBoostingRegressor(
        n_estimators=best_gb_params["n_estimators"],
        learning_rate=best_gb_params["learning_rate"],
        max_depth=best_gb_params["max_depth"],
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
    )
    gb_tuned = MultiOutputRegressor(gb_base_tuned)
    gb_tuned.fit(X_train_scaled, y_train)

    y_pred_gb_tuned_train = gb_tuned.predict(X_train_scaled)
    y_pred_gb_tuned_test = gb_tuned.predict(X_test_scaled)

    print("\n--- FINAL TUNED GRADIENT BOOSTING ---")
    gb_tuned_train_metrics = evaluate_model(
        "Gradient Boosting (tuned) - Train", y_train, y_pred_gb_tuned_train
    )
    gb_tuned_test_metrics = evaluate_model(
        "Gradient Boosting (tuned) - Test", y_test, y_pred_gb_tuned_test
    )

    # détails tx, ty, tz
    evaluate_model_multi("Gradient Boosting (tuned) - Train", y_train, y_pred_gb_tuned_train)
    evaluate_model_multi("Gradient Boosting (tuned) - Test",  y_test,  y_pred_gb_tuned_test)

    # 2) Ensemble simple : moyenne RF_tuned + GB_tuned
    # Construction d’un prédicteur combiné basé sur la moyenne des sorties des modèles optimisés.

    print("\n" + "=" * 60)
    print("STEP 3.3 - SIMPLE ENSEMBLE (RF TUNED + GB TUNED)")
    print("=" * 60)

    y_pred_ensemble_train = (y_pred_rf_tuned_train + y_pred_gb_tuned_train) / 2.0
    y_pred_ensemble_test = (y_pred_rf_tuned_test + y_pred_gb_tuned_test) / 2.0

    ensemble_train_metrics = evaluate_model(
        "Ensemble (RF tuned + GB tuned) - Train", y_train, y_pred_ensemble_train
    )
    ensemble_test_metrics = evaluate_model(
        "Ensemble (RF tuned + GB tuned) - Test", y_test, y_pred_ensemble_test
    )

    # détails tx, ty, tz
    evaluate_model_multi("Ensemble (RF tuned + GB tuned) - Train", y_train, y_pred_ensemble_train)
    evaluate_model_multi("Ensemble (RF tuned + GB tuned) - Test",  y_test,  y_pred_ensemble_test)

    # 5) Tableau global Step 2 + Step 3
    # Permet de mesurer l’amélioration réelle apportée par l’optimisation.

    advanced_data = {
        "Model": [
            "Random Forest (tuned)",
            "Gradient Boosting (tuned)",
            "Ensemble RF+GB (tuned)",
        ],
        "Train RMSE": [
            rf_tuned_train_metrics["rmse"],
            gb_tuned_train_metrics["rmse"],
            ensemble_train_metrics["rmse"],
        ],
        "Test RMSE": [
            rf_tuned_test_metrics["rmse"],
            gb_tuned_test_metrics["rmse"],
            ensemble_test_metrics["rmse"],
        ],
        "Train R²": [
            rf_tuned_train_metrics["r2"],
            gb_tuned_train_metrics["r2"],
            ensemble_train_metrics["r2"],
        ],
        "Test R²": [
            rf_tuned_test_metrics["r2"],
            gb_tuned_test_metrics["r2"],
            ensemble_test_metrics["r2"],
        ],
    }

    advanced_df = pd.DataFrame(advanced_data)

    advanced_comparison_df = pd.concat(
        [comparison_df, advanced_df],
        ignore_index=True,
    )

    print("\n" + "=" * 80)
    print("STEP 3 - EXTENDED MODEL COMPARISON (WITH STEP 2 MODELS)")
    print("=" * 80)
    print(advanced_comparison_df.to_string(index=False))

    return advanced_comparison_df

