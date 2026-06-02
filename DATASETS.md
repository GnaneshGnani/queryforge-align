# QueryForge-Align Datasets

## Source

- Dataset: `xlangai/spider`
- Dataset revision: `6232cc3fad6d54c62b3ba23a364083a98ff36a17`
- Splits used: `train` and `validation`
- Database archive: `data/spider.zip` from the same Hugging Face dataset repo

## Materialized Data

The preparation step downloads the Spider rows and the SQLite database archive,
extracts the database files, and writes manifests under:

- `data/spider/manifests/train.jsonl`
- `data/spider/manifests/validation.jsonl`
- `data/spider/databases/<db_id>/<db_id>.sqlite`

The completed full validation eval uses all `1034` validation rows.

## Row Schema

Each manifest row contains:

- `id`: stable Spider split/index ID
- `dataset`: `spider`
- `split`: train or validation
- `db_id`: Spider database ID
- `db_path`: local SQLite path used for execution accuracy
- `question`: natural-language question
- `sql`: reference SQL
- `schema_text`: serialized database schema supplied to the model

## Commands

```bash
cd /fs/nexus-scratch/gnanesh/queryforge-align
python3 -u src/data/spider.py --config configs/data_spider.yaml
```

## Notes

Execution accuracy is the primary metric. Exact SQL is included only as a
secondary diagnostic because many semantically equivalent queries are not exact
string matches.
