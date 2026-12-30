# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto prático de Machine Learning voltado para a detecção de fraudes em transações reais de cartão de crédito, com foco no tratamento de **classes altamente desbalanceadas**, comparação de modelos pelas métricas corretas e explicabilidade com **SHAP**.

## 🎯 O Problema e o Desbalanceamento

Na base de dados utilizada, **99,83%** das transações são legítimas (`Class = 0`) e apenas **0,17%** são fraudes (`Class = 1`).

Nesse cenário, a **acurácia engana**: um modelo ingênuo que sempre prevê "não é fraude" atingiria mais de 99% de acurácia, mas falharia completamente em seu objetivo real. Por isso, o foco da avaliação sai da acurácia e vai para as métricas da **classe de fraude (1)**:
- **Recall (Revocação):** Mede quantas das fraudes reais o modelo conseguiu capturar (métrica prioritária para reduzir prejuízos).
- **Precisão:** Mede quantas das transações marcadas como fraude eram, de fato, fraudulentas (evita bloqueios indevidos de clientes).
- **F1-Score:** Média harmônica que equilibra Precisão e Recall.

## 🛠️ Preparação dos Dados

Os dados são carregados diretamente via URL (sem necessidade de subir o arquivo `.csv`, que ultrapassa o limite de 100 MB do GitHub):
- **Variáveis:** `Time` (tempo decorrido), `Amount` (valor da transação), `V1` a `V28` (componentes transformados via PCA por privacidade) e `Class` (alvo).
- **Engenharia de atributos e escala:** Criação de `Amount_log` utilizando `np.log1p` para reduzir a assimetria dos valores e padronização com `StandardScaler`.
- **Divisão Treino/Teste:** Separação de 70% treino e 30% teste utilizando `stratify=y` para preservar a proporção original de fraudes em ambos os conjuntos.
- **Experimentação de Balanceamento:** Criação de subconjuntos de *undersampling* e *oversampling* (`SMOTE`).

## 📊 Comparação dos Modelos (Classe 1 - Fraude)

| Modelo | Precision | Recall | F1-Score | Observações |
| :--- | :---: | :---: | :---: | :--- |
| **Regressão Logística (Baseline)** | 0,86 | 0,69 | 0,76 | Limiar padrão (`0.5`), ROC AUC = `0.932` |
| **Regressão Logística (Limiar 0.3)** | 0,83 | 0,72 | 0,77 | Aumento de recall reduzindo o limiar para `0.3` |
| **Random Forest** | 0,74 | **0,80** | 0,77 | Maior recall (`n_estimators=50`, `max_depth=10`, `class_weight="balanced"`) |
| **XGBoost** | **0,94** | 0,78 | **0,85** | Melhor equilíbrio geral (`scale_pos_weight=10`) |

## ⚙️ Ajuste de Limiar, Hiperparâmetros e SHAP

- **Limiar de Decisão:** Na Regressão Logística, a redução do limiar de `0.5` para `0.3` elevou o recall da classe de fraude de **0,69** para **0,72** (mantendo precisão de `0,83`).
- **GridSearchCV:** A busca em grade no XGBoost com foco em `scoring="recall"` (`cv=3`) encontrou os melhores hiperparâmetros: `{'max_depth': 5, 'n_estimators': 100}`.
- **Explicabilidade (SHAP):** A análise de importância de atributos e os valores SHAP (`shap.plots.bar`) foram aplicados ao XGBoost sobre amostras de teste (`x_test[:100]`), permitindo visualizar quais componentes PCA e atributos mais pesaram na classificação de cada transação como fraude.

## 🔄 Diferenças e Evoluções em Relação à Aula

- Inclusão de blocos dedicados para testes de **undersampling** e **oversampling (SMOTE)**.
- Uso de `scale_pos_weight=10` no XGBoost para penalizar mais os erros na classe minoritária.
- Limitação da profundidade (`max_depth=10`) e `n_estimators=50` no Random Forest para controlar o *overfitting* e o tempo de execução.

## 🚀 Como Executar

1. Clone este repositório:
   git clone [https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git](https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git)

2. Instale as dependências:
    pip install -r requirements.txt
3. Abra e execute o notebook no Jupyter Notebook ou Google Colab