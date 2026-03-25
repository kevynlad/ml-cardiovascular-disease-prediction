# 🫀 Predição de Doenças Cardíacas - Machine Learning para Medicina

Este projeto faz parte de estudos e pesquisas acadêmicas focadas na aplicação de **Machine Learning para Medicina**, especificamente na predição de doenças cardiovasculares. O objetivo principal é desenvolver um modelo preditivo robusto e interpretável que auxilie na identificação de pacientes sob risco, utilizando dados clínicos e de estilo de vida.

---

## 🔬 Metodologia da Pesquisa

O pipeline do projeto foi construído para seguir as melhores práticas experimentais de Machine Learning médico, garantindo validação clínica, alta interpretabilidade e tratamento de dados adequado. As etapas dividem-se em:

### 1. Tratamento de Dados e Pré-processamento
Nossa base de dados contém atributos essenciais de saúde. O pré-processamento foca em lidar com ruídos e preparar os dados para o modelo:
- **Base de Dados Limpa**: `cardio_clean.csv` (limpeza de valores não plausíveis como pressões sanguíneas impossíveis, e remoção de *outliers*).
- **Padronização (Scaling)**: O uso de `StandardScaler` garante que variáveis contínuas (idade, peso, etc.) tenham escala adequada.
- **Divisão do Dataset**: Utilizou-se validação cruzada estratificada em 5 partições (5-fold CV) para treinamento confiável e `train_test_split` (80/20) para avaliação final em dados não vistos.

### 2. Análise de Variáveis (Features)
As variáveis estão organizadas em grupos clínicos compreensíveis:
- **Demografia**: Idade (anos), Sexo.
- **Antropometria**: Altura (cm), Peso (kg), IMC.
- **Sinais Vitais**: Pressão Sistólica e Diastólica.
- **Laboratório / Metabólico**: Colesterol, Glicose.
- **Estilo de Vida**: Tabagismo, Alcoolismo, Atividade Física.

A matriz de Correlação de Pearson e Histograma de Distribuição são elaborados durante a análise exploratória.

### 3. Treinamento e Avaliação de Modelo
O modelo principal adotado é o **Random Forest** calibrado para captar interações não-lineares nos dados laboratoriais e vitais.
- **Métricas Chave**: O projeto aprimorou relatórios com **F1-Macro** (garantindo que acertos/erros em pacientes doentes e não doentes tenham o mesmo peso), **ROC-AUC** (~0.7961) e **Precision-Recall AUC**.
- **Diagnósticos Visuais**: Foram traçadas curvas ROC, Matriz de Confusão, Curva de Calibração, Curva de Aprendizado e Curva de Validação para parâmetros como `max_depth`.

### 4. Interpretabilidade do Modelo (XAI)
Para ter o grau de transparência exigido na ciência médica:
- **SHAP (SHapley Additive exPlanations)**: Utilizado para extrair o impacto global e local das features no risco de doença cardiovascular. Permite analisar um paciente individualmente (ex: *Waterfall Plot*).
- **LIME (Local Interpretable Model-agnostic Explanations)**: Focado em gerar explicações compreensíveis em nível de paciente para validar as predições do Random Forest.

---

## 📁 Estrutura do Repositório

- `cardio_clean.csv`: Base de dados tratada e pronta para o processamento.
- `cardio.py`: Script principal unificado em Python. Conduz desde o carregamento até o treinamento em cross-validation, gerando também todos os gráficos e relatórios XAI (SHAP e LIME).
- `cardio_rebuild.ipynb` (e demais notebooks): Notebooks interativos exibindo a jornada do dado iterativamente, passo a passo, incluindo documentações dos resultados.

---

## 🚀 Como Executar o Projeto

**Pré-requisitos**: Certifique-se de ter os pacotes de dados instalados (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `shap` e `lime`).
As dependências XAI (SHAP/LIME) são automaticamente instaladas se não presentes durante a execução de `cardio.py`.

```bash
# Executando o script principal
python cardio.py
```

O script irá treinar o modelo, gerar os resultados no terminal (F1-Macro, ROC-AUC) e plotar sequencialmente todos os diagnósticos gráficos, finalizando com as explicações SHAP e LIME.

---

## 📊 Resultados e Conclusão
Os testes comprovam uma pontuação sustentável e forte discriminação entre as classes do alvo clínico (`cardio=0` e `cardio=1`) com uma acurácia generalizada ao invés de decorar os dados (mitigado pelo *max_depth* e avaliado pela Curva de Aprendizado). As variáveis como **Pressão Sistólica** e **Idade** mostraram ser líderes absolutas na importância global (Top Importances by RF e SHAP) para indicar o risco das anomalias avaliadas.
