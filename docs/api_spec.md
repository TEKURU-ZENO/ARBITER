# ARBITER: OpenAPI 3.1 REST API Specification

```yaml
openapi: 3.1.0
info:
  title: ARBITER Trust Infrastructure API
  description: Calibrated, multi-agent LLM evaluation, benchmark execution, and trust graph querying engine.
  version: 1.0.0
servers:
  - url: http://localhost:8000/v1
    description: Local Development Gateway
  - url: https://arbiter-api.internal/v1
    description: Production API Gateway

paths:
  /judge:
    post:
      summary: Single-Judge Execution
      operationId: evaluateSingleJudge
      security:
        - BearerAuth: []
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/SingleJudgeRequest'
      responses:
        '200':
          description: Evaluation Successful
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/SingleJudgeResponse'
        '400':
          $ref: '#/components/responses/400BadRequest'
        '429':
          $ref: '#/components/responses/429RateLimited'

  /evaluate:
    post:
      summary: Full Deliberative Council Evaluation
      operationId: evaluateCouncil
      security:
        - BearerAuth: []
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/CouncilEvaluationRequest'
      responses:
        '200':
          description: Calibrated Evaluation Payload Returned
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/CalibratedEvaluationResponse'

  /compare:
    post:
      summary: Pairwise Model Comparison
      operationId: compareModels
      security:
        - BearerAuth: []
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/CompareRequest'
      responses:
        '200':
          description: Win/Loss Matrix & Preference Verdict
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/CompareResponse'

  /benchmark/run:
    post:
      summary: Trigger Async Benchmark Suite
      operationId: runBenchmark
      security:
        - BearerAuth: []
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: '#/components/schemas/BenchmarkRunRequest'
      responses:
        '202':
          description: Benchmark Job Enqueued
          content:
            application/json:
              schema:
                $ref: '#/components/schemas/JobAcceptedResponse'

  /graph/query:
    post:
      summary: Execute Cypher Query on Neo4j Trust Knowledge Graph
      operationId: queryTrustGraph
      security:
        - BearerAuth: []
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [cypher]
              properties:
                cypher:
                  type: string
                  example: "MATCH (j:Judge)-[r:OVER_SCORED]->(p:Prompt) RETURN j, r, p LIMIT 10"
      responses:
        '200':
          description: Graph Query Results Returned

  /trust/{judge}:
    get:
      summary: Get Historical Trust Score & Fingerprint for a Judge
      operationId: getJudgeTrust
      parameters:
        - name: judge
          in: path
          required: true
          schema:
            type: string
      responses:
        '200':
          description: Trust Score Breakdown Payload

components:
  securitySchemes:
    BearerAuth:
      type: http
      scheme: bearer
      bearerFormat: JWT

  schemas:
    SingleJudgeRequest:
      type: object
      required: [prompt, response, judge_name]
      properties:
        prompt:
          type: string
        response:
          type: string
        judge_name:
          type: string
          example: "gpt-4o-correctness"
        rubric:
          type: string

    SingleJudgeResponse:
      type: object
      properties:
        score:
          type: number
          format: float
        confidence:
          type: number
          format: float
        rationale:
          type: string

    CouncilEvaluationRequest:
      type: object
      required: [prompt, response]
      properties:
        prompt:
          type: string
        response:
          type: string
        reference_answer:
          type: string
        enable_debate:
          type: boolean
          default: true

    CalibratedEvaluationResponse:
      type: object
      properties:
        consensus_score:
          type: number
        calibrated_score:
          type: number
        confidence_interval:
          type: array
          items:
            type: number
          example: [82.4, 88.6]
        ece:
          type: number
        is_verified:
          type: boolean

    JobAcceptedResponse:
      type: object
      properties:
        job_id:
          type: string
          format: uuid
        status:
          type: string
          example: "QUEUED"

  responses:
    400BadRequest:
      description: Invalid JSON or Parameter Schema
    429RateLimited:
      description: Request limit exceeded (60 req/min per API Key)
```
