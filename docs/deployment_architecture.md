# ARBITER: Deployment Architecture & Infrastructure Blueprint

## Infrastructure Topology Diagram

```
[ Ingress Controller / NGINX ]
             │
             ├──> [ FastAPI Gateway Containers (3x Replicas) ]
             │            │
             │            ├──> [ Redis (Broker & Cache) ]
             │            │
             │            └──> [ Celery Worker Pool (Auto-scaling) ]
             │                     │
             │                     ├──> [ GPU Worker Nodes (vLLM / DeBERTa NLI) ]
             │                     └──> [ CPU Worker Nodes (Metrics / Math) ]
             │
             ├──> [ PostgreSQL Enterprise (Primary + Standby) ]
             ├──> [ Neo4j Enterprise Cluster (3-Node Core) ]
             ├──> [ Qdrant Vector Database Cluster ]
             │
             └──> [ Observability Stack ]
                      ├──> Prometheus + Grafana
                      └──> MLflow Server
```

---

## Service Container Map & Port Allocations

| Service Name | Container Image | Internal Port | External Port | Volume Mount / Storage |
| :--- | :--- | :--- | :--- | :--- |
| **api-gateway** | `arbiter/api:latest` | 8000 | 8000 | `/var/log/arbiter` |
| **celery-worker-cpu**| `arbiter/worker:latest` | N/A | N/A | Application Code |
| **celery-worker-gpu**| `arbiter/worker-gpu:latest`| N/A | N/A | NVLink / CUDA Shared Mem |
| **redis** | `redis:7-alpine` | 6379 | 6379 | `redis_data` |
| **postgres** | `postgres:16-alpine` | 5432 | 5432 | `postgres_data` |
| **neo4j** | `neo4j:5-enterprise` | 7474, 7687 | 7474, 7687 | `neo4j_data`, `neo4j_logs` |
| **qdrant** | `qdrant/qdrant:latest` | 6333, 6334 | 6333, 6334 | `qdrant_storage` |
| **prometheus** | `prom/prometheus:latest`| 9090 | 9090 | `prometheus_data` |
| **grafana** | `grafana/grafana:latest` | 3000 | 3000 | `grafana_storage` |
| **mlflow** | `ghcr.io/mlflow/mlflow` | 5000 | 5000 | `mlflow_artifacts` |

---

## Production Docker Compose Blueprint (`docker-compose.yml`)

```yaml
version: '3.8'

services:
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_DB: arbiter_db
      POSTGRES_USER: arbiter_user
      POSTGRES_PASSWORD: arbiter_password
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  neo4j:
    image: neo4j:5-enterprise
    environment:
      NEO4J_AUTH: neo4j/arbiter_graph_password
      NEO4J_ACCEPT_LICENSE_AGREEMENT: "yes"
    ports:
      - "7474:7474"
      - "7687:7687"
    volumes:
      - neo4j_data:/data

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_storage:/qdrant/storage

  api-gateway:
    build:
      context: .
      dockerfile: Dockerfile
    command: uvicorn arbiter.api.main:app --host 0.0.0.0 --port 8000 --workers 4
    ports:
      - "8000:8000"
    depends_on:
      - postgres
      - redis
      - neo4j
      - qdrant

volumes:
  postgres_data:
  neo4j_data:
  qdrant_storage:
```

---

## GPU Scheduling & Kubernetes Scaling Path

- **GPU Resource Limits**: NVIDIA Container Toolkit binding GPU devices via Kubernetes device plugin (`nvidia.com/gpu: 1` per worker container).
- **Auto-Scaling Policy**: Horizontal Pod Autoscaler (HPA) triggering on queue depth (`celery_queue_length > 100`) or CPU utilization (`> 75%`).
