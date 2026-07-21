"""Validator-side local execution of miner submissions (EIREL_EXEC_MODE=local).

Lets a validator run miner submissions on its OWN cluster — pulling owner-signed
rosters + hash-pinned archives — instead of invoking miners through the owner
proxy, so it observes response/latency/cost/tool-use first-hand.
"""
