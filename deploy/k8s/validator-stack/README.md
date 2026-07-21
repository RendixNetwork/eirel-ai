# Validator-local execution stack (`EIREL_EXEC_MODE=local`)

The services a validator runs in its **own** k3s so it can execute miner
submissions itself instead of through the owner proxy — making the
stake-weighted-median consensus aggregate first-hand observations rather than one
forgeable owner oracle. Apply this only if you run `EIREL_EXEC_MODE=local`.

## What's here

| Service | Port | Role |
|---|---|---|
| `provider-proxy` | 8092 | the validator's own metered LLM gateway (its own API keys) |
| `web-search` / `url-fetch` / `rag` / `sandbox` | 8085/8087/8088/8091 | tool services miners call directly |
| `ledger-sink` | 8000 | owner-api in `EIREL_OWNER_API_ROLE=ledger` — the local tool-call attestation sink |
| `redis` | 6379 | budget ledger + rate-limit store |

All run in namespace **`eirel-system`** (labeled `name: eirel-system`). The miner
NetworkPolicy pure-pod egress branch matches these by `namespaceSelector {name:
eirel-system}` + `podSelector {app: <service>}`, so miner pods in `eirel-miners`
reach them and nothing else (no open internet — LLM traffic is proxy-only).

## Deploy

```bash
# 1. Create the secret from the template (generate tokens with `openssl rand -hex 32`)
cp secret.example.yaml secret.yaml && $EDITOR secret.yaml
kubectl apply -f secret.yaml

# 2. Apply the stack
kubectl apply -k .

# 3. Point the validator-engine at it (env on the engine pod/compose):
#    EIREL_EXEC_MODE=local
#    EIREL_OWNER_HOTKEY=<subnet owner ss58>
#    EIREL_TOOL_JOB_SIGNING_KEY=<same as the secret>
#    EIREL_LOCAL_PROVIDER_PROXY_URL=http://provider-proxy.eirel-system.svc.cluster.local:8092
#    EIREL_LOCAL_PROVIDER_PROXY_TOKEN=<EIREL_PROVIDER_PROXY_MASTER_TOKEN>
#    EIREL_LOCAL_LEDGER_URL=http://ledger-sink.eirel-system.svc.cluster.local:8000
#    EIREL_LOCAL_LEDGER_TOKEN=<same as the secret>
#    EIREL_VALIDATOR_RUNTIME_SYSTEM_NAMESPACE=eirel-system
#    EIREL_VALIDATOR_RUNTIME_NAMESPACE=eirel-miners
#    # Tool URLs the runtime manager injects into miner pods:
#    EIREL_WEB_SEARCH_TOOL_URL=http://web-search-tool-service.eirel-system.svc.cluster.local:8085
#    EIREL_URL_FETCH_TOOL_URL=http://url-fetch-tool-service.eirel-system.svc.cluster.local:8087
#    EIREL_RAG_TOOL_URL=http://rag-tool-service.eirel-system.svc.cluster.local:8088
#    EIREL_SANDBOX_TOOL_SERVICE_URL=http://sandbox-tool-service.eirel-system.svc.cluster.local:8091
```

## Notes / trust model

- The signing key + tokens are **validator-generated** and identical across the
  engine, proxy and tools; they never enter a miner pod. The miner only ever
  forwards a per-job HMAC token it can't forge.
- The validator pays all eval LLM/tool spend; `EIREL_RUN_BUDGET_USD` (proxy)
  caps per-miner-run LLM cost.
- `ledger-sink` uses SQLite on a **PVC** (`pvc.yaml`, default StorageClass — k3s
  ships local-path) so the attestation ledger survives a pod restart mid-run. If
  your cluster has no default StorageClass, swap the volume back to an `emptyDir`
  (loss fail-closes attestation to empty, which is conservative).
- Residual owner trust after this: *who competes* + *what tasks* (both committed
  in the owner-signed roster / hash-pinned archives). That's the commit-reveal
  frontier, not this stack.
- For a host-NAT topology (proxy/tools in docker-compose, miners in k3s) use
  `docker-compose.validator.local.yml` + set `SERVER_A_HOST_IP` instead.
