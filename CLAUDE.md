# Project Atlas

The instructions for coding agents are in `AGENTS.md`. Read that file in full before editing anything, then `ATLAS_MASTER_SPEC.md` (the newest version at the top wins) and `docs/DECISIONS.md`.

The short form: never expose `.env`; never place an order; no new data or instruments without the owner; M1 is for stop verification only; no market regimes; nothing from 2024 on may steer research; ledgers and logs under `research/` are never deleted or reset; all trade profit comes from `atlas.execution.simulate`; the files listed in `atlas/atlas_core/protected.py` change only with the owner's approval and a spec version; every experiment on the research years is counted.
