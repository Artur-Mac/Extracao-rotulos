# Extração Multirrótulo de Atributos Imobiliários sob Supervisão Parcial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Artur-Mac/Extracao-rotulos/blob/main/notebooks/extracao_atributos_colab.ipynb)

Classificador multirrótulo baseado em Transformers (`XLM-RoBERTa` e `BERTimbau`) para extração de **6 atributos** (*elevador*, *aceita_animais*, *vaga_garagem*, *mobiliado*, *portaria_acesso*, *lavanderia*) a partir de descrições textuais de anúncios imobiliários, comparando a evidência do texto com os campos estruturados do portal para detectar potenciais omissões e contradições explícitas.

---

## Principais Resultados (`max_length=512`)

| Frente | Resultado |
|---|---|
| **Perda Mascarada vs. Negativo Assumido** | Máscara tri-estado ($m_{ic} \in \{0, 1\}$) eleva a transferência zero-shot EN → Recife de `0.3360 ± 0.0154` para **`0.5281 ± 0.0221`** (**+19,2 p.p.** na média dos 5 folds; `+19,3 p.p.` OOF, $p < 0,0001$). |
| **Adaptação em Cascata (`E5c`)** | Pré-adaptação sequencial `XLM-R → Kaggle EN (N=24.893) → ZAP Silver PT-BR (N=2.000)` atinge **`0.9538 ± 0.0108`** zero-shot no Gold Recife (vs. `0.8632` `BERTimbau + Silver`, `0.7987` `XLM-R + Silver`, `0.5281` `XLM-R + Kaggle`). |
| **Modelo Final em Validação Cruzada (5 folds)** | **`E5c_xlmr_kaggle_silver@1.00`** atinge **`0.9756 ± 0.0112`** F1 Macro (`0.9757` OOF agregado, `F1 Micro = 0.9729`, `ECE OOF = 0.0123`; `0.9781` OOF com guarda híbrida NegEx). |
| **Janela de Contexto (`256 → 512`)** | Na ablação controlada da própria cascata `E5c`, **27 de 38** falsos negativos em `256` tokens ocorriam em anúncios truncados (`25` recuperados em `512`), elevando o F1 de `0.9174` → **`0.9756`** (**+5,83 p.p.**) e reduzindo erros OOF de `69 → 26`. |
| **Regras Lexicais vs. Transformer** | Regras + NegEx atingem `0.9650` OOF (diferença de `+1,07 p.p.`, $p = 0,1332$). Nos `23` positivos fora do léxico, `E5c` recupera **`16/23`** (`69,6%`) e `BERTimbau + Silver` **`17/23`** (`73,9%`) contra `0/23` das regras. |
| **Aplicação em Dados Inéditos (`N=1.743`)** | Detecção automática de potenciais omissões cadastrais em **499 imóveis (28,6% / 688 células)**. |
| **Inferência CPU (`4 threads`, `warmup=5`)** | **ONNX FP32** (`1058,7 MB`, **`103,4 ms/anúncio`** no comprimento natural / `341,3 ms` padded 512 vs. PyTorch `162,1 ms` / `389,7 ms`, `max_diff = 3e-6`); INT8 dinâmico descartado por divergência (`max_diff = 0.862`). |

---

## Estrutura do Repositório

- [`notebooks/extracao_atributos_colab.ipynb`](notebooks/extracao_atributos_colab.ipynb): notebook executável (modo `reproduce_fast` em 1 clique no Google Colab, baixando automaticamente os pesos da Release `v1.0-checkpoints`, ou `train_full`).
- [`src/vereda_evidence/`](src/vereda_evidence/): pré-processamento e deduplicação MinHash, máscara tri-estado + NegEx + Cleanlab, classificador Transformer com padding dinâmico, calibração (Temperature Scaling), explicabilidade Leave-One-Out, serviço de auditoria, PPI++ e exportação ONNX.
- [`pipelines/`](pipelines/): scripts sequenciais de ingestão, pré-rotulagem, treino em 5 folds, auditoria e verificação automática de consistência (`verify_consistency.py`).
- [`configs/`](configs/): taxonomia dos 6 atributos com padrões lexicais e regras de negação (`taxonomy.yaml`) e grade de experimentos (`experiments.yaml`).
- [`data/processed/`](data/processed/) e [`artifacts/`](artifacts/): partições processadas compactas (`Gold N=200`, `Silver N=2.000`, `Pool N=1.743`), predições OOF, métricas reconciliadas e figuras.
- [`tests/`](tests/): suíte de testes unitários e de contrato (`pytest`).

---

## Como Executar

### Google Colab (1 clique)
Abra pelo botão **Open in Colab** no topo e execute **Ambiente de execução → Executar tudo**. A segunda célula clona o repositório, instala apenas dependências ausentes e baixa automaticamente os checkpoints (`vereda_winner` e `vereda_winner_fp32.onnx`) da Release pública.

### Localmente
```bash
pip install -r requirements-colab.txt && pip install --no-deps -e .
pytest -v
python pipelines/verify_consistency.py
```
