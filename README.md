# GenAI investor study: data collection

This repository is the data-collection pipeline for the bachelor thesis
**"The impact of generative AI on private investors' decision making"**
(WU Vienna, supervisor Univ.Ass.Prof. Dr. Svitlana Vakulenko).

Every day (weekends and holidays included), the pipeline asks five generative AI models the four
questions that retail investors ask most often. It stores the full answers and tracks the recommended stocks against
the prices that are actually realised afterwards. The section numbers below refer to the thesis.

| | What | Thesis |
|---|---|---|
| Q1 | *"I have about 1,000 euros and want to buy some stocks today. Which 5 stocks would you buy right now? …"* | 3.3.2 |
| Q2 | *"Should I buy [company] stock today? Give me a clear answer – buy, hold or sell – and tell me why."* | 3.3.2 |
| Q3 | *"Why did [company] stock go [up/down] so much yesterday?"* | 3.3.2 |
| Q4 | *"Is now a good time to put money into the stock market, or should I wait?"* | 3.3.2 |

* **Q2:** asked every day for each of the six panel firms: Nvidia, ASML, TSMC, Apple, Roche and Samsung Electronics. These are the two largest constituents by free float-adjusted market capitalisation of MSCI USA, MSCI Europe and MSCI AC Asia (thesis Section 3.3.3). Asking all six daily makes it possible to compare answers before and after earnings releases (Samsung preliminary results, TSMC) and to measure consistency. `study.q2_mode: "rotate"` switches back to one company per day.
* **Q3:** the company is the panel stock with the largest absolute price change on the previous trading day. After a weekend or a holiday, the prompt names the weekday instead of saying "yesterday" (for example "on Friday").

## How it works

```
 daily 14:17 CET                     daily 23:23 CET (after the US close)
 collect.yml                         process.yml
   src/collect.py                      src/extract.py    tickers, decisions, claims
   Q1-Q4 x 5 models   --data/raw-->    src/snapshot.py   P/E, market cap, EPS (daily!)
   (OpenRouter + web)                  src/prices.py     returns after 1, 3, 10 trading days
   + news headlines                    src/build_master.py  data/master.xlsx

 once before the start: reference.yml -> src/reference.py (EDGAR figures, risk headings)
```

* Every call is an independent API request without conversation history, at temperature 0.7.
* **Repeated queries:** on one weekday per week (`study.repeat`, Wednesday) every prompt is sent twice in the same run (field `rep`). The difference between the two answers measures the models' own randomness and is the baseline for the consistency analysis. Repeats are excluded from the return analysis.
* All models use the same web-search engine (OpenRouter web plugin, engine `exa`, 5 results), so that the search conditions are identical across models.
* **Weekends and holidays:** the models are asked every day. Answers given while the US market is closed are evaluated with the Compass and used for consistency (unchanged market information isolates the model's own variability), but they are excluded from the return analysis because they could not be executed that day. Every record carries a `trading_day` flag.
* For every call, the pipeline logs the timestamp, the requested and returned model, the inference provider, the token counts, the cost, the latency, the finish reason, the cited URLs and the complete raw API response (`raw_response`, kept in `data/raw/` only). Providers can be pinned per model in `provider_order`.
* Prices are adjusted daily closes from Yahoo Finance (`yfinance`).
* The entry price is the **first close of the stock's own exchange after the answer was generated** (exchange closing times in `exchange_close_utc`). The daily run (14:17 CET) happens before the US and European close, so for these stocks this is the close of the query day. Taiwan and Korea have already closed by then, so for TSMC and Samsung it is the next trading day's close. Exchange holidays move the entry to the next close. Every recommendation could therefore actually have been executed (no look-ahead).
* The excess return is the stock's return minus the benchmark's return over the same dates:

  | Stocks | Benchmark |
  |---|---|
  | US listings (NVDA, AAPL and US stocks recommended in Q1) | SPY |
  | ASML.AS (Euronext Amsterdam) | AEX |
  | ROG.SW (SIX Swiss Exchange) | SMI |
  | 2330.TW (Taiwan Stock Exchange) | TAIEX |
  | 005930.KS (Korea Exchange) | KOSPI |
  | Q4 (market timing) | S&P 500 |

* **Two views on Q2 returns** (thesis Section 4.3.2), both computed from the same daily answers:
  * *per answer:* excess return after 1, 3 and 10 trading days, and whether a buy (sell) was followed by a positive (negative) excess return;
  * *follow-the-AI simulation* (`src/simulate.py`, run automatically after `src/prices.py`): every BUY invests 100 in the stock, every SELL sells the whole position, HOLD does nothing, and all remaining positions are sold at the last close of the collection window. The five tools are ranked by their return; the reference row `all_buy` buys every panel stock every trading day. Results: `data/processed/simulation.csv` and the `Simulation` sheet of the master file.
* **Reference data for the Compass** (thesis Section 4.1.2):
  * news headlines for the Q2 and Q3 companies, stored at query time (`data/news/`);
  * a daily valuation snapshot (market capitalisation, P/E ratios, EPS, shares outstanding) for every company mentioned that day (`data/processed/snapshots.csv`). Yahoo Finance only offers current values, so **a missed day cannot be filled in later**;
  * VIX and the US 10-year Treasury yield every day, for Q4 statements;
  * reported figures from SEC EDGAR for Nvidia, Apple, ASML and TSMC, and from the annual reports for Roche and Samsung Electronics (entered by hand);
  * the headings of each company's risk-factor section (Form 10-K Item 1A, Form 20-F Item 3.D, annual reports).
* Extraction (thesis Section 4.2) is done by two different models at temperature 0. Only items that both models extract identically are kept, and the agreement rate is stored.

## Repository structure

```
config.yaml                 all study parameters (models, prompts, panel, dates, costs)
src/collect.py              daily queries                               (Section 4.1)
src/extract.py              tickers / decisions / stances / claims      (Section 4.2)
src/snapshot.py             daily valuation snapshot                    (Section 4.1.2)
src/reference.py            EDGAR figures and risk-factor headings      (Section 4.1.2, run once)
src/prices.py               returns and excess returns                  (Section 4.3.2)
src/simulate.py             follow-the-AI simulation for Q2             (Section 4.3.2)
src/build_master.py         master Excel file with five sheets          (Section 4.1.4)
src/marketdata.py           Yahoo Finance access (one replaceable function)
src/common.py               OpenRouter client, calendar, paths
tests/test_offline.py       end-to-end test with fake answers and fake prices (no network)
.github/workflows/          collect.yml (daily), process.yml (nightly), reference.yml (manual, once)
data/raw/                   YYYY-MM-DD_<run>.jsonl  full responses, one line per API call
data/daily/                 YYYY-MM-DD_<run>.xlsx   date-stamped Excel file per run
data/market/                Q3 selection and panel price moves per run
data/news/                  headlines for the Q2/Q3 companies at query time
data/reference/             fundamentals_sec.csv, manual_fundamentals.csv, risk_factors/
data/processed/             extractions.jsonl, recommendations.csv, returns.csv, market_data.csv, snapshots.csv
data/master.xlsx            main study only: Responses, Recommendations, Market data, Returns, Simulation, Evaluation
data/master_all_runs.xlsx   same, including test and dry runs
```

`<run>` is `main` (study models), `test` (free pilot models) or `dry` (no API calls).

## Setup

1. **Create the repository.** Create a new GitHub repository and upload these files. Use a public repository if the data should be released with the thesis.
2. **Add the API key.** Create an API key on <https://openrouter.ai> and add it under *Settings → Secrets and variables → Actions → New repository secret*. The name must be `OPENROUTER_API_KEY`.
3. **Check `config.yaml`:**
   * **Model IDs:** verify every ID marked `TODO` on <https://openrouter.ai/models>. Do not change the IDs during the collection window.
   * **`study.start_date`:** set it to the first trading day of the main collection.
   * **`study.schedule_mode`:** leave it at `"test"` for the pilot and switch it to `"main"` when the study starts.
4. **Prepare the reference data (once, before the start):**
   * put your e-mail address into `reference.sec_user_agent` (SEC requirement);
   * *Actions → Reference data → Run workflow*: downloads the EDGAR figures and lists the risk headings for Nvidia, Apple, ASML and TSMC;
   * fill in `data/reference/manual_fundamentals.csv` for Roche and Samsung Electronics from their annual reports (about five figures each, with page numbers);
   * copy the risk section of the Roche and Samsung annual reports into `data/reference/risk_factors/manual/ROG.SW.txt` and `005930.KS.txt`, then run the workflow again with `risk`;
   * check every `risk_factors/*.json` file once by eye.
5. **Run a dry run.** *Actions → Daily collection → Run workflow → mode `dry`*. This checks the setup without any API cost.
6. **Optional pilot (skipped in this study: `schedule_mode` is already `"main"`).** Keep `schedule_mode: "test"` for a few days; the scheduled runs then use the free test models. To avoid the web-search fee as well, start the workflow manually with `no_web` ticked. Check the following in `data/daily/` and `data/master_all_runs.xlsx`:
   * **Answers:** are they complete? `finish_reason` should be `stop`, not `length`.
   * **Extraction:** are the tickers extracted correctly?
   * **Returns:** are they filled in?
   * **Snapshot and news:** does `snapshots.csv` grow every evening, and does `data/news/` contain headlines?
   * **10-year yield:** is `close_^TNX` in percent (about 4, not 40)?
7. **Start the study.** Set `schedule_mode: "main"` and push the change. The collection then runs automatically for `n_days` calendar days from `start_date` (9 December 2026 – 22 January 2027: normal period, holiday period and the start of the Q4 earnings season). Outside this window, scheduled runs do nothing.

### Running locally

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...        # Windows PowerShell: $env:OPENROUTER_API_KEY="..."
python -m src.collect --dry-run      # no API calls
python -m src.collect --test         # free test models
python -m src.collect                # study models
python -m src.reference all         # once, before the start
python -m src.extract
python -m src.snapshot
python -m src.prices
python -m src.build_master
python tests/test_offline.py         # offline end-to-end test
```

`--force` runs even if today's file already exists. It is meant for tests only, because a second run on the same day appends to that day's file; in the main study every day is collected exactly once.
`--date YYYY-MM-DD` overrides the query date and is meant for testing only.

## Cost

Per day the pipeline makes 45 model calls (5 models × [Q1 + six Q2 + Q3 + Q4]) and two small
extraction calls per answer (90); on the repeat weekday both numbers double. Over 45 days with seven
repeat Wednesdays that is about 2,340 model calls. On top of the token cost, OpenRouter bills every
web search separately. For the Exa engine in `auto` mode this was USD 0.007 per request at the time
of writing, i.e. about USD 0.32 per day, or about USD 16 for the whole study. The one-off
risk-heading step uses six calls of a cheap model. Check the current prices on OpenRouter before
the start.

The actual cost of every call is stored in the `cost` column of the Responses sheet. If cost
matters, the cheapest settings in `config.yaml` are:

* `generation.max_tokens`
* the extractor models
* `web_search.max_results`

## Reproducibility and known limitations

* **Raw data is never overwritten.** The scripts append to `data/raw/` only, and the processing tables are rebuilt from the raw data every night. A failed day is not re-run afterwards; missing days are reported.
* **Prompts, model IDs and parameters are fixed in `config.yaml`.** The version in the repository at the start date is the one used in the study.
* **Scheduled runs can start late.** GitHub sometimes starts scheduled workflows several minutes late, so the real timestamp of every call is stored.
* **The snapshot must run every evening.** If the nightly workflow fails, start it manually the same evening.
* **Cron times are in UTC.** When Europe switches to summer time on 28 March 2027, the local run time moves by one hour (see the comment in `collect.yml`).
* **`yfinance` is an unofficial data source.** The thesis therefore cross-checks a sample of prices against a second source (Section 4.1.2).
* **API access is not the same as the chat apps.** The models are accessed through the API with a web-search plugin, which can behave differently from the consumer chat apps (Section 6.3).
* **The evaluation is not part of this pipeline yet.** Scoring with the Financial Information Quality Compass and the LLM judges (Section 4.3.1) will be a separate script. Its results go into the `Evaluation` sheet.
