"""
================================================================================
PIPELINE DE CLASSIFICAÇÃO DE RISCO DE SAÚDE
================================================================================
Agente de ML para classificação ALTO / MÉDIO / BAIXO risco de doença crônica
com base em procedimentos realizados por beneficiários de plano de saúde.

Autor  : Pipeline gerado para gestão de risco de saúde
Python : 3.10+
Libs   : scikit-learn, xgboost, lightgbm, shap, imbalanced-learn, pandas, etc.
================================================================================
"""

# ==============================================================================
# 0. IMPORTS
# ==============================================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # backend sem display (Colab / servidor)
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
import joblib
import json
from datetime import datetime

# Pré-processamento e utilitários
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler, LabelEncoder, OrdinalEncoder
)
from sklearn.impute import SimpleImputer

# Modelos
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

# Desbalanceamento
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBALANCED_AVAILABLE = True
except ImportError:
    IMBALANCED_AVAILABLE = False
    ImbPipeline = Pipeline   # fallback

# Métricas
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)

# SHAP (explainabilidade)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ==============================================================================
# 1. CONFIGURAÇÕES GLOBAIS
# ==============================================================================
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
CV_FOLDS      = 5
N_ITER_SEARCH = 30          # iterações do RandomizedSearchCV
OUTPUT_DIR    = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Mapeamento de risco (target)
RISK_LABELS  = {0: "BAIXO", 1: "MÉDIO", 2: "ALTO"}

# Procedimentos que sinalizam doenças crônicas (lista configurável)
# Ajuste conforme a codificação real do seu sistema (TUSS, CBHPM, CID etc.)
CHRONIC_PROCEDURES = {
    "alto": [
        "HEMODIALISE", "QUIMIOTERAPIA", "RADIOTERAPIA",
        "INSULINOTERAPIA", "TRANSPLANTE_RENAL",
        "CATETERISMO_CARDIACO", "BYPASS_CORONARIANO"
    ],
    "medio": [
        "ECOCARDIOGRAMA", "HOLTER", "ENDOSCOPIA",
        "COLONOSCOPIA", "DENSITOMETRIA", "ESPIROMETRIA",
        "TESTE_ERGOMETRICO", "DOPPLER_VASCULAR"
    ],
    "baixo": [
        "CONSULTA_CLINICA", "VACINACAO", "EXAME_SANGUE_ROTINA",
        "RAIO_X", "ULTRASSOM_GERAL"
    ]
}


# ==============================================================================
# 2. GERAÇÃO DE DADOS SINTÉTICOS (substitua pela carga real)
# ==============================================================================
def generate_synthetic_data(n_samples: int = 100_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Gera um dataset sintético que simula registros de um plano de saúde.

    SUBSTITUA ESTA FUNÇÃO pela leitura dos dados reais:
        df = pd.read_csv("dados_saude.csv")
        ou
        df = pd.read_excel("dados_saude.xlsx")
    """
    rng = np.random.default_rng(seed)

    # Lista de procedimentos (TUSS simplificado)
    todos_procs = (
        CHRONIC_PROCEDURES["alto"] +
        CHRONIC_PROCEDURES["medio"] +
        CHRONIC_PROCEDURES["baixo"]
    )

    # Probabilidades desiguais para simular o desbalanceamento informado
    # 90 % → risco 0 (BAIXO), ~10 % → risco 1 ou 2
    proc_weights = (
        [0.02] * len(CHRONIC_PROCEDURES["alto"]) +
        [0.05] * len(CHRONIC_PROCEDURES["medio"]) +
        [0.18] * len(CHRONIC_PROCEDURES["baixo"])
    )
    proc_weights = np.array(proc_weights) / sum(proc_weights)

    n_matriculas = n_samples // 3   # cada matrícula pode aparecer várias vezes

    matriculas   = rng.integers(100_000, 999_999, size=n_samples)
    idades       = rng.integers(0, 90, size=n_samples)
    procedimentos = rng.choice(todos_procs, size=n_samples, p=proc_weights)

    # ── regra determinística de risco (simplificada) ──────────────────────────
    # Em dados reais o target virá do seu processo de negócio / CRM de saúde
    def calc_risk(proc, idade):
        if proc in CHRONIC_PROCEDURES["alto"] and idade > 50:
            return 2   # ALTO
        if proc in CHRONIC_PROCEDURES["medio"] or (
            proc in CHRONIC_PROCEDURES["alto"] and idade <= 50
        ):
            return 1   # MÉDIO
        return 0       # BAIXO

    targets = np.array([calc_risk(p, i) for p, i in zip(procedimentos, idades)])

    df = pd.DataFrame({
        "matricula"  : matriculas,
        "procedimento": procedimentos,
        "idade"      : idades,
        "risco"      : targets
    })

    # Introduz ~5 % de nulos para exercitar o tratamento
    for col in ["procedimento", "idade"]:
        mask = rng.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    return df


# ==============================================================================
# 3. ANÁLISE EXPLORATÓRIA (EDA)
# ==============================================================================
def run_eda(df: pd.DataFrame, target_col: str = "risco") -> None:
    """Estatísticas descritivas, distribuições e correlações."""

    print("\n" + "=" * 70)
    print("  1. ANÁLISE EXPLORATÓRIA (EDA)")
    print("=" * 70)

    # 3.1 Visão geral
    print("\n── Shape:", df.shape)
    print("\n── Tipos:\n", df.dtypes)
    print("\n── Primeiras linhas:\n", df.head(3).to_string())
    print("\n── Estatísticas descritivas (numéricas):\n",
          df.describe().to_string())

    # 3.2 Valores nulos
    nulls = df.isnull().sum()
    print("\n── Valores nulos por coluna:\n", nulls[nulls > 0].to_string())

    # 3.3 Distribuição das classes
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = df[target_col].map(RISK_LABELS).value_counts()
    counts.plot(kind="bar", ax=axes[0], color=["#2ecc71", "#f39c12", "#e74c3c"])
    axes[0].set_title("Distribuição das Classes de Risco")
    axes[0].set_ylabel("Frequência")
    axes[0].tick_params(axis="x", rotation=0)
    pct = counts / counts.sum() * 100
    axes[1].pie(pct, labels=pct.index, autopct="%.1f%%",
                colors=["#2ecc71", "#f39c12", "#e74c3c"])
    axes[1].set_title("Proporção (%)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_class_distribution.png", dpi=120)
    plt.close()
    print("\n[EDA] Gráfico salvo → outputs/eda_class_distribution.png")

    # 3.4 Distribuição de idade por classe
    plt.figure(figsize=(8, 4))
    for risk_val, label in RISK_LABELS.items():
        subset = df[df[target_col] == risk_val]["idade"].dropna()
        subset.plot(kind="kde", label=label)
    plt.title("Distribuição de Idade por Classe de Risco")
    plt.xlabel("Idade")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_age_distribution.png", dpi=120)
    plt.close()
    print("[EDA] Gráfico salvo → outputs/eda_age_distribution.png")

    # 3.5 Top procedimentos por classe
    top_procs = (
        df.groupby([target_col, "procedimento"])
          .size()
          .reset_index(name="count")
          .sort_values("count", ascending=False)
          .groupby(target_col)
          .head(5)
    )
    print("\n── Top 5 procedimentos por classe:\n", top_procs.to_string())


# ==============================================================================
# 4. ENGENHARIA DE FEATURES
# ==============================================================================
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria features derivadas que enriquecem o poder preditivo do modelo.

    Decisão técnica: features derivadas (flag de procedimento crônico,
    faixa etária) aumentam a separabilidade das classes sem vazamento de dados
    porque usam apenas conhecimento de domínio estático (lista de procedimentos).
    """
    df = df.copy()

    # Faixa etária (variável ordinal mais estável que idade contínua)
    bins   = [0, 18, 35, 50, 65, 120]
    labels = ["0-18", "19-35", "36-50", "51-65", "66+"]
    df["faixa_etaria"] = pd.cut(df["idade"], bins=bins, labels=labels, right=False)

    # Flag binária: procedimento é de alto risco?
    df["proc_alto_risco"] = df["procedimento"].isin(
        CHRONIC_PROCEDURES["alto"]
    ).astype(int)

    # Flag: procedimento é de médio risco?
    df["proc_medio_risco"] = df["procedimento"].isin(
        CHRONIC_PROCEDURES["medio"]
    ).astype(int)

    return df


# ==============================================================================
# 5. PRÉ-PROCESSAMENTO
# ==============================================================================
def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str]
) -> ColumnTransformer:
    """
    Constrói o ColumnTransformer que será encadeado no Pipeline do sklearn.

    Decisão técnica:
    - Numérico  → imputação pela mediana (robusta a outliers) + StandardScaler
    - Categórico→ imputação pela moda + OrdinalEncoder
      (OrdinalEncoder é preferível ao OneHot quando há muitas categorias
       de procedimento, reduzindo a dimensionalidade)
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num",  numeric_transformer,    numeric_features),
        ("cat",  categorical_transformer, categorical_features)
    ])

    return preprocessor


# ==============================================================================
# 6. CONSTRUÇÃO DOS MODELOS
# ==============================================================================
def build_models(preprocessor: ColumnTransformer, use_smote: bool = True) -> dict:
    """
    Retorna dicionário com 3 pipelines completos (pré-proc + modelo).

    Decisão técnica sobre desbalanceamento:
    - SMOTE gera amostras sintéticas APENAS no treino (via pipeline),
      evitando vazamento de dados para o conjunto de teste.
    - Se SMOTE não estiver disponível, usa class_weight='balanced'.
    """
    PipelineClass = ImbPipeline if (IMBALANCED_AVAILABLE and use_smote) else Pipeline
    smote_step    = [("smote", SMOTE(random_state=RANDOM_STATE,
                                     k_neighbors=3))] if (IMBALANCED_AVAILABLE and use_smote) else []

    # ── Logistic Regression (baseline) ────────────────────────────────────────
    lr = PipelineClass(steps=[
        ("preprocessor", preprocessor),
        *smote_step,
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight=None if (IMBALANCED_AVAILABLE and use_smote) else "balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE
        ))
    ])

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf = PipelineClass(steps=[
        ("preprocessor", preprocessor),
        *smote_step,
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight=None if (IMBALANCED_AVAILABLE and use_smote) else "balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    # ── Gradient Boosting (XGBoost > LightGBM > sklearn GBM) ─────────────────
    if XGB_AVAILABLE:
        gb_clf = xgb.XGBClassifier(
            use_label_encoder=False,
            eval_metric="mlogloss",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        gb_name = "XGBoost"
    elif LGB_AVAILABLE:
        gb_clf = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        )
        gb_name = "LightGBM"
    else:
        gb_clf = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=RANDOM_STATE
        )
        gb_name = "GradientBoosting"

    gb = PipelineClass(steps=[
        ("preprocessor", preprocessor),
        *smote_step,
        ("classifier", gb_clf)
    ])

    return {
        "Logistic Regression": lr,
        "Random Forest"      : rf,
        gb_name              : gb
    }


# ==============================================================================
# 7. TREINAMENTO COM OTIMIZAÇÃO DE HIPERPARÂMETROS
# ==============================================================================
def train_with_search(
    model_name: str,
    pipeline   : Pipeline,
    X_train    : pd.DataFrame,
    y_train    : pd.Series
) -> Pipeline:
    """
    Executa RandomizedSearchCV para o modelo indicado.

    Decisão técnica: RandomizedSearchCV > GridSearchCV em datasets grandes
    porque amostra aleatoriamente o espaço de hiperparâmetros, reduzindo
    o tempo de busca mantendo boa cobertura.
    """
    param_distributions = {
        "Logistic Regression": {
            "classifier__C"      : np.logspace(-3, 2, 20),
            "classifier__solver" : ["lbfgs", "saga"]
        },
        "Random Forest": {
            "classifier__n_estimators" : [100, 200, 400],
            "classifier__max_depth"    : [None, 10, 20, 30],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__max_features" : ["sqrt", "log2"]
        }
    }

    # Para XGBoost / LightGBM / GBM
    default_gb_params = {
        "classifier__n_estimators"  : [100, 200, 300],
        "classifier__learning_rate" : [0.01, 0.05, 0.1],
        "classifier__max_depth"     : [3, 5, 7]
    }

    params = param_distributions.get(model_name, default_gb_params)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator          = pipeline,
        param_distributions= params,
        n_iter             = N_ITER_SEARCH,
        scoring            = "f1_macro",    # macro porque classes desbalanceadas
        cv                 = cv,
        n_jobs             = -1,
        random_state       = RANDOM_STATE,
        verbose            = 1,
        refit              = True
    )

    print(f"\n[TREINO] Otimizando hiperparâmetros: {model_name} ...")
    search.fit(X_train, y_train)
    print(f"  Melhores parâmetros: {search.best_params_}")
    print(f"  Melhor F1-macro (CV): {search.best_score_:.4f}")

    return search.best_estimator_


# ==============================================================================
# 8. AVALIAÇÃO
# ==============================================================================
def evaluate_model(
    name    : str,
    model   : Pipeline,
    X_test  : pd.DataFrame,
    y_test  : pd.Series
) -> dict:
    """Calcula e exibe métricas completas + salva matriz de confusão e ROC."""

    y_pred      = model.predict(X_test)
    y_proba     = model.predict_proba(X_test)
    classes     = model.classes_
    n_classes   = len(classes)
    label_names = [RISK_LABELS[c] for c in classes]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # AUC-ROC multiclasse (ovr)
    try:
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    print(f"\n{'─'*60}")
    print(f"  MODELO: {name}")
    print(f"{'─'*60}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 (macro): {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print("\n  Classification Report:\n")
    print(classification_report(y_test, y_pred,
                                target_names=label_names, zero_division=0))

    # ── Matriz de confusão ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Matriz de Confusão – {name}")
    plt.tight_layout()
    fname = name.replace(" ", "_").lower()
    plt.savefig(OUTPUT_DIR / f"cm_{fname}.png", dpi=120)
    plt.close()

    # ── Curva ROC (one-vs-rest) ───────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    for i, (cls, label) in enumerate(zip(classes, label_names)):
        RocCurveDisplay.from_predictions(
            (y_test == cls).astype(int),
            y_proba[:, i],
            name=label,
            ax=ax,
            color=colors[i % len(colors)]
        )
    ax.set_title(f"Curva ROC (OvR) – {name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"roc_{fname}.png", dpi=120)
    plt.close()

    print(f"[AVALIAÇÃO] Gráficos salvos → outputs/cm_{fname}.png | roc_{fname}.png")

    return dict(model=name, accuracy=acc, precision=prec,
                recall=rec, f1=f1, auc=auc)


# ==============================================================================
# 9. EXPLAINABILIDADE (SHAP)
# ==============================================================================
def explain_model(
    model         : Pipeline,
    X_sample      : pd.DataFrame,
    feature_names : list[str],
    model_name    : str = "best_model"
) -> None:
    """
    Gera SHAP summary plot e retorna as top features.

    Decisão técnica: usamos TreeExplainer para modelos baseados em árvore
    (muito mais rápido que KernelExplainer) e LinearExplainer para LR.
    """
    if not SHAP_AVAILABLE:
        print("[SHAP] Biblioteca não disponível. Pulando explainabilidade.")
        return

    # Transforma X_sample através do preprocessor do pipeline
    preprocessor = model.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X_sample)

    clf = model.named_steps["classifier"]

    try:
        if isinstance(clf, (RandomForestClassifier,
                             GradientBoostingClassifier)) or \
           (XGB_AVAILABLE and isinstance(clf, xgb.XGBClassifier)) or \
           (LGB_AVAILABLE and isinstance(clf, lgb.LGBMClassifier)):
            explainer    = shap.TreeExplainer(clf)
            shap_values  = explainer.shap_values(X_transformed)
        else:
            explainer   = shap.LinearExplainer(clf, X_transformed)
            shap_values = explainer.shap_values(X_transformed)

        # Para multiclasse shap_values é lista; usa classe ALTO (índice 2)
        sv = shap_values[2] if isinstance(shap_values, list) else shap_values

        # Obtém nomes das features transformadas
        try:
            tf_names = preprocessor.get_feature_names_out()
        except Exception:
            tf_names = [f"feat_{i}" for i in range(X_transformed.shape[1])]

        plt.figure(figsize=(10, 6))
        shap.summary_plot(sv, X_transformed,
                          feature_names=tf_names,
                          show=False,
                          max_display=15)
        plt.title(f"SHAP – Importância das Features (Classe ALTO)")
        plt.tight_layout()
        fname = model_name.replace(" ", "_").lower()
        plt.savefig(OUTPUT_DIR / f"shap_{fname}.png", dpi=120,
                    bbox_inches="tight")
        plt.close()
        print(f"[SHAP] Gráfico salvo → outputs/shap_{fname}.png")

    except Exception as e:
        print(f"[SHAP] Erro ao gerar explicações: {e}")


# ==============================================================================
# 10. AGENTE DE DECISÃO
# ==============================================================================
class HealthRiskAgent:
    """
    Agente de decisão de risco de saúde.

    Encapsula o modelo treinado e fornece:
    - Classe prevista (BAIXO / MÉDIO / ALTO)
    - Probabilidades por classe
    - Justificativa textual em linguagem natural
    """

    # Regras de negócio para justificativa (knowledge base)
    _JUSTIFICATIVAS = {
        2: (  # ALTO
            "O beneficiário apresenta alto risco de doença crônica. "
            "Procedimentos realizados indicam tratamento ativo de condição grave "
            "e/ou idade elevada combinada com intervenções de alta complexidade. "
            "Recomenda-se acompanhamento intensivo pelo gestor de casos."
        ),
        1: (  # MÉDIO
            "O beneficiário apresenta risco moderado. "
            "Foram identificados procedimentos diagnósticos associados ao "
            "rastreamento ou monitoramento de condições crônicas. "
            "Recomenda-se avaliação preventiva e monitoramento periódico."
        ),
        0: (  # BAIXO
            "O beneficiário apresenta baixo risco. "
            "Os procedimentos registrados são compatíveis com cuidados preventivos "
            "e consultas de rotina. Manter acompanhamento regular."
        )
    }

    def __init__(self, pipeline: Pipeline, feature_names: list[str]) -> None:
        self.pipeline      = pipeline
        self.feature_names = feature_names
        self.classes_      = pipeline.classes_

    def predict_decision(self, input_data: dict | pd.DataFrame) -> dict:
        """
        Parâmetros
        ----------
        input_data : dict ou DataFrame com colunas: matricula, procedimento,
                     idade, faixa_etaria, proc_alto_risco, proc_medio_risco

        Retorna
        -------
        dict com:
          - classe_prevista   : label string (BAIXO/MÉDIO/ALTO)
          - codigo_risco      : int (0/1/2)
          - probabilidades    : {BAIXO: float, MÉDIO: float, ALTO: float}
          - justificativa     : texto em linguagem natural
          - confianca         : probabilidade máxima
        """
        if isinstance(input_data, dict):
            df_input = pd.DataFrame([input_data])
        else:
            df_input = input_data.copy()

        # Garante que todas as features esperadas existam
        for col in self.feature_names:
            if col not in df_input.columns:
                df_input[col] = np.nan

        df_input = df_input[self.feature_names]

        pred_class = self.pipeline.predict(df_input)[0]
        proba      = self.pipeline.predict_proba(df_input)[0]

        prob_dict = {
            RISK_LABELS[cls]: round(float(p), 4)
            for cls, p in zip(self.classes_, proba)
        }
        confianca = round(float(max(proba)), 4)

        # Justificativa enriquecida com contexto do input
        base_just = self._JUSTIFICATIVAS[pred_class]
        proc       = input_data.get("procedimento", "N/A") if isinstance(input_data, dict) else "N/A"
        idade      = input_data.get("idade", "N/A")        if isinstance(input_data, dict) else "N/A"
        extra = (
            f" [Contexto avaliado: procedimento='{proc}', idade={idade} anos, "
            f"confiança do modelo={confianca:.1%}]"
        )

        return {
            "classe_prevista": RISK_LABELS[pred_class],
            "codigo_risco"   : int(pred_class),
            "probabilidades" : prob_dict,
            "confianca"      : confianca,
            "justificativa"  : base_just + extra
        }


# ==============================================================================
# 11. MAIN – ORQUESTRADOR DO PIPELINE
# ==============================================================================
def main() -> None:
    print("\n" + "=" * 70)
    print("  PIPELINE DE RISCO DE SAÚDE – INÍCIO")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ── 11.1 Carregamento dos dados ───────────────────────────────────────────
    # PARA DADOS REAIS: descomente a linha adequada abaixo
    # df = pd.read_csv("dados_saude.csv")
    # df = pd.read_excel("dados_saude.xlsx")
    print("\n[DADOS] Gerando dataset sintético (substitua por dados reais)...")
    df = generate_synthetic_data(n_samples=100_000)
    print(f"  Shape: {df.shape}")

    TARGET_COL = "risco"

    # ── 11.2 EDA ──────────────────────────────────────────────────────────────
    run_eda(df, target_col=TARGET_COL)

    # ── 11.3 Engenharia de features ───────────────────────────────────────────
    print("\n[FEATURES] Engenharia de features...")
    df = engineer_features(df)

    # Define colunas (exclui matrícula — é identificador, não feature preditiva)
    NUMERIC_FEATURES     = ["idade", "proc_alto_risco", "proc_medio_risco"]
    CATEGORICAL_FEATURES = ["procedimento", "faixa_etaria"]
    ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    print(f"  Features: {ALL_FEATURES}")
    print(f"  Distribuição do target:\n{y.map(RISK_LABELS).value_counts().to_string()}")

    # ── 11.4 Split treino / teste (estratificado) ─────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y          # mantém proporção das classes
    )
    print(f"\n[SPLIT] Treino: {X_train.shape[0]:,} | Teste: {X_test.shape[0]:,}")

    # ── 11.5 Preprocessor + pipelines ────────────────────────────────────────
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    models       = build_models(preprocessor, use_smote=IMBALANCED_AVAILABLE)

    # ── 11.6 Treino com busca de hiperparâmetros ──────────────────────────────
    print("\n[TREINO] Iniciando treinamento e otimização dos modelos...")
    trained_models = {}
    for name, pipeline in models.items():
        trained_models[name] = train_with_search(name, pipeline, X_train, y_train)

    # ── 11.7 Avaliação ────────────────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("  RESULTADOS DE AVALIAÇÃO")
    print("=" * 70)

    results = []
    for name, model in trained_models.items():
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)

    # Tabela comparativa
    results_df = pd.DataFrame(results).set_index("model")
    print("\n── Tabela Comparativa:\n")
    print(results_df.round(4).to_string())

    # ── 11.8 Seleciona melhor modelo (por F1 macro) ───────────────────────────
    best_name  = results_df["f1"].idxmax()
    best_model = trained_models[best_name]
    print(f"\n[SELEÇÃO] Melhor modelo: {best_name}  (F1={results_df.loc[best_name,'f1']:.4f})")

    # ── 11.9 SHAP (amostra de 2 000 registros para performance) ──────────────
    sample_idx = X_test.sample(min(2000, len(X_test)), random_state=RANDOM_STATE).index
    explain_model(best_model, X_test.loc[sample_idx], ALL_FEATURES, best_name)

    # ── 11.10 Exporta modelo treinado ─────────────────────────────────────────
    model_path = OUTPUT_DIR / "health_risk_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"\n[EXPORT] Modelo salvo → {model_path}")

    # Salva metadados do modelo
    meta = {
        "model_name"  : best_name,
        "trained_at"  : datetime.now().isoformat(),
        "features"    : ALL_FEATURES,
        "classes"     : RISK_LABELS,
        "metrics"     : results_df.loc[best_name].to_dict()
    }
    with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[EXPORT] Metadados salvos → outputs/model_metadata.json")

    # ── 11.11 Demonstração do Agente de Decisão ───────────────────────────────
    print("\n" + "=" * 70)
    print("  DEMONSTRAÇÃO DO AGENTE DE DECISÃO")
    print("=" * 70)

    agent = HealthRiskAgent(best_model, ALL_FEATURES)

    casos_demo = [
        {
            "matricula"      : 123456,
            "procedimento"   : "HEMODIALISE",
            "idade"          : 67,
            "faixa_etaria"   : "66+",
            "proc_alto_risco": 1,
            "proc_medio_risco": 0
        },
        {
            "matricula"      : 234567,
            "procedimento"   : "ECOCARDIOGRAMA",
            "idade"          : 48,
            "faixa_etaria"   : "36-50",
            "proc_alto_risco": 0,
            "proc_medio_risco": 1
        },
        {
            "matricula"      : 345678,
            "procedimento"   : "CONSULTA_CLINICA",
            "idade"          : 28,
            "faixa_etaria"   : "19-35",
            "proc_alto_risco": 0,
            "proc_medio_risco": 0
        }
    ]

    for caso in casos_demo:
        resultado = agent.predict_decision(caso)
        print(f"\n  Matrícula : {caso['matricula']}")
        print(f"  Entrada   : proc={caso['procedimento']}, idade={caso['idade']}")
        print(f"  ► Risco   : {resultado['classe_prevista']}  (confiança {resultado['confianca']:.1%})")
        print(f"  ► Probab. : {resultado['probabilidades']}")
        print(f"  ► Justif. : {resultado['justificativa'][:120]}...")

    # ── 11.12 Como carregar o modelo depois ──────────────────────────────────
    print("\n" + "─" * 70)
    print("  PARA USAR O MODELO SALVO DEPOIS:")
    print("─" * 70)
    print("""
    import joblib, pandas as pd
    from health_risk_pipeline import HealthRiskAgent, ALL_FEATURES

    model = joblib.load("outputs/health_risk_model.joblib")
    agent = HealthRiskAgent(model, ALL_FEATURES)

    novo_caso = {
        "matricula": 999999, "procedimento": "HEMODIALISE",
        "idade": 72, "faixa_etaria": "66+",
        "proc_alto_risco": 1, "proc_medio_risco": 0
    }
    print(agent.predict_decision(novo_caso))
    """)

    print("\n[FIM] Pipeline concluído com sucesso!")
    print(f"      Todos os artefatos estão em → {OUTPUT_DIR.resolve()}/\n")


# ==============================================================================
# ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    main()
