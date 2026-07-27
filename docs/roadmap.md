# ARBITER: Master Development Roadmap & Repository Milestones

## Release Strategy & Phased Timeline

```
v0.1        v0.2          v0.3         v0.4          v0.5       v0.6       v0.7         v0.8       v0.9        v1.0
 │           │             │            │             │          │          │            │          │           │
 Phase 1 ──> Phase 2 ──> Phase 3 ──> Phase 4 ──> Phase 5 ──> Phase 6 ──> Phase 7 ──> Phase 8 ──> Phase 9/10 ──> Phase 11/12
(Core)     (Stats)     (Council)    (Verify)      (Graph)    (Drift)    (RedTeam)  (Dashboard) (Bench/Infra)  (Release)
```

---

## Detailed Milestone & Phase Mapping

| Milestone | Phase | Target Duration | Primary Deliverables & Output |
| :--- | :--- | :--- | :--- |
| **Phase 0** | System Design | 4–7 days | Complete 13 architectural specs under `docs/` |
| **v0.1** | Phase 1: Core Engine | 1 week | Single Judge, Rubric engine, FastAPI, CLI (`arbiter judge`) |
| **v0.2** | Phase 2: Reliability | 1 week | Cohen/Fleiss Kappa, ECE, Bayesian confidence intervals, Variance |
| **v0.3** | Phase 3: Judge Council| 2 weeks | Specialized multi-agent judges, LangGraph debate & consensus |
| **v0.4** | Phase 4: Verification | 2 weeks | Claim extraction, SentenceTransformers + DeBERTa NLI verifier |
| **v0.5** | Phase 5: Trust Graph | 2 weeks | Neo4j property knowledge graph, GraphRAG memory injection |
| **v0.6** | Phase 6: Drift Observatory| 2 weeks | PSI, KS test longitudinal drift tracking & alerts |
| **v0.7** | Phase 7: Adversarial | 2 weeks | Automated prompt mutation suite & robustness score ($\Delta S_{adv}$) |
| **v0.8** | Phase 8: Dashboard | 2 weeks | React + Plotly + D3 explainability dashboard |
| **v0.9** | Phase 9 & 10: Bench/Infra | 4 weeks | MT-Bench/HumanEval suite, Docker, Redis/Celery scale |
| **v1.0** | Phase 11 & 12: Production | 3 weeks | Unsupervised rubric discovery, PyPI release, docs |

---

## Verification Criteria for v1.0 Production Readiness

1. **Test Coverage**: $> 90\%$ line coverage across core metrics, graph adapters, and API endpoints.
2. **Performance SLA**: Single-prompt evaluation response time $< 2.5s$ (with local cached models) or $< 5.0s$ (multi-agent debate).
3. **Graph Consistency**: Zero dangling edges or unindexed nodes across $1,000,000+$ evaluation events.
