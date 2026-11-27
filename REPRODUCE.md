# Мақаланың нәтижелерін қайталау

Деректер жиындары репозиторийге кірмейді (лицензия мен көлем себебінен). Оларды README-дегі сілтемелерден жүктеп, мына қалталарға салыңыз:

| Жиын | Қалта | Файл |
|---|---|---|
| OULAD | `data/oulad/` | `anonymisedData.zip` немесе `studentVle.csv` |
| ASSISTments 2009–2010 | `data/assistments/` | `skill_builder_data_corrected_collapsed.csv` |
| EdNet KT1 форматы (алдын ала тәжірибе) | `data/ednet/` | `KT1/u*.csv` |
| EdNet KT4 | `data/ednet_kt4/` | `u*.csv` |

Содан кейін:

```bash
pip install -r requirements.txt
python run_all.py        # барлық эксперимент, нәтиже results/ қалтасында
python run_kt4.py data/ednet_kt4   # нақты EdNet KT4, тарих әр пайдаланушы бойынша бөлінеді
python run_protocol_b.py                              # 7а-кесте, синтетикалық журнал
python run_protocol_b.py --assist data/assistments    # 7а-кесте, ASSISTments
python run_protocol_b.py --oulad data/oulad              # 7а-кесте, OULAD
python attack_sim.py     # прототиптегі шабуыл сценарийлері (9-кесте)
pytest tests             # автоматтандырылған тесттер
```

Барлық кездейсоқ процестер `lmssec/config.py` ішіндегі `SEED = 42` мәнімен бекітілген.

## Мақала кестелері мен файлдардың сәйкестігі

| Мақалада | Файл |
|---|---|
| 2-кесте (журналдар) | `results/datasets/<жиын>/summary.json` |
| 5-, 7-кестелер (модельдер, А хаттамасы) | `results/datasets/<жиын>/metrics.csv` |
| 6-кесте (шек) | `results/datasets/synthetic/threshold_sweep.csv` |
| 8-кесте (шабуыл түрлері) | `results/datasets/<жиын>/detection_by_attack.csv` |
| 9-кесте (сценарийлер) | `results/datasets/<жиын>/attack_simulation.csv` |
| 10-кесте (тәуекелдер) | `results/datasets/synthetic/risk_register.csv` |
| 11-кесте (посткванттық қол алысу) | `results/pqc_handshake.csv` |
| 7а-кесте (В хаттамасы, Е1/Е2, бутстрэп, 5 бастапқы мән, RF) | `results/protocol_b/table7a_*.csv`, `protocol_b_*.json` |
| Әр әрекеттен кейінгі бағалау (4,5 %, 0,25 %, 2,1 %) | `results/protocol_b/protocol_b_synthetic.json` → `per_action` |
| Ағындық өңдеу | `results/bigdata_benchmark.csv` |

Оқытылған модельдер (`ueba_model.joblib`) көлемі үлкен болғандықтан репозиторийге салынбаған; `python run_all.py` оларды қайта жасайды.

## EdNet KT4

`lmssec/data/ednet_kt4.py` кемінде 4 белсенді күні бар пайдаланушылардан 800-ін таңдайды (seed 42) және әр пайдаланушының оқиғаларын оның медианалық белсенді күні 2019-01-01 күніне түсетіндей бүтін тәулікке жылжытады. Сонда ортақ шекара әр пайдаланушы тарихын екіге бөледі және тест кезеңінде оқыту тарихы жоқ пайдаланушы болмайды. Нәтижелер: `results/datasets/ednet-kt4/`. `results/datasets/ednet-20261111-001331/` – синтетикалық KT1 форматындағы журналмен алдын ала тәжірибе.
