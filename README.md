# health_risk_pipeline

Sistema experimental de *Machine Learning* desenvolvido para identificar possíveis doenças crônicas através da análise de exames clínicos simulados.

O projeto utiliza o algoritmo **Random Forest** para classificação de pacientes com base em dados laboratoriais fictícios, permitindo explorar técnicas de ciência de dados aplicadas à saúde.

---

# Objetivo do Projeto

O objetivo deste projeto é estudar e demonstrar como algoritmos de aprendizado de máquina podem auxiliar na identificação precoce de doenças crônicas utilizando padrões encontrados em exames médicos.

Este projeto possui caráter:

- Educacional
- Acadêmico
- Experimental

---

# Como Funciona

O modelo recebe informações de exames clínicos simulados, como:

- Glicose
- Colesterol
- Pressão arterial
- IMC
- Frequência cardíaca
- Idade
- Histórico clínico

Após o processamento dos dados, o algoritmo realiza uma previsão indicando possíveis tendências de doenças crônicas.

---

# Algoritmo Utilizado

## Random Forest Classifier

O projeto utiliza o algoritmo:

```python
RandomForestClassifier
```

Motivos da escolha:

- Alta eficiência em classificação
- Boa precisão
- Redução de overfitting
- Fácil interpretação
- Excelente desempenho com múltiplas variáveis

---

# Tecnologias Utilizadas

- Python 3
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

---

# Estrutura do Projeto

```bash
cerebro.0.0.1/
│
├── data/
│   └── exames_ficticios.csv
│
├── models/
│   └── modelo_random_forest.pkl
│
├── notebooks/
│   └── analise.ipynb
│
├── src/
│   ├── preprocessamento.py
│   ├── treinamento.py
│   └── previsao.py
│
├── requirements.txt
└── README.md
```

---

# Instalação

## Clone o repositório

```bash
git clone https://github.com/berga-tman/cerebro.0.0.1.git
```

## Entre na pasta

```bash
cd cerebro.0.0.1
```

## Instale as dependências

```bash
pip install -r requirements.txt
```

---

# Executando o Projeto

## Treinar o modelo

```bash
python src/treinamento.py
```

## Realizar previsões

```bash
python src/previsao.py
```

---

# Resultados

O modelo foi treinado utilizando separação entre dados de treino e teste para validação das métricas de desempenho.

Métricas analisadas:

- Accuracy
- Precision
- Recall
- F1-Score

Exemplo:

```bash
Accuracy: 89%
Precision: 87%
Recall: 91%
```

---

# Exemplo de Previsão

```python
from previsao import prever

resultado = prever(
    glicose=180,
    colesterol=240,
    pressao=15,
    imc=31
)

print(resultado)
```

---

# Aviso

Este projeto utiliza dados fictícios e não deve ser utilizado para diagnósticos médicos reais.

Seu propósito é exclusivamente educacional e experimental.

---

# Melhorias Futuras

- Implementação de Deep Learning
- API com FastAPI
- Dashboard interativo
- Deploy em nuvem
- Integração com banco de dados
- Uso de datasets reais anonimizados

---

# Autor

Desenvolvido por Bernardo Alcantara

GitHub: https://github.com/berga-tman

---

# Licença

Este projeto está sob a licença MIT.
