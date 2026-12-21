# Status of all 300 roadmap steps

**Done: 193 · Partial: 56 · Not done: 51**

Done means built and covered by a test or a manual run that I report in test-report.md. Partial means something real exists with the gap stated. Not done means nothing was built, or it needs things only you can provide.


## Phase 1 — Planning and foundation

| # | Step | Status | Note |
|---|---|---|---|
| 1 | Finalize CAUSALMIND requirements. | Done |  |
| 2 | Define problem statement and objectives. | Done |  |
| 3 | Define functional and non-functional requirements. | Done |  |
| 4 | Identify target users and business use cases. | Done |  |
| 5 | Research existing products and academic literature. | Partial | No literature review written; only design reasoning in README |
| 6 | Define the system architecture. | Done |  |
| 7 | Select the technology stack. | Done |  |
| 8 | Design the database architecture. | Done |  |
| 9 | Create GitHub repository. | Not done | No remote repo created; project is local files only (not a git repository) |
| 10 | Set up VS Code and development environment. | Partial | Sandbox environment only, not your machine |
| 11 | Install Python, Node.js, Git and PostgreSQL. | Partial | Sandbox environment only, not your machine |
| 12 | Create frontend and backend projects. | Done |  |
| 13 | Configure environment variables. | Done |  |
| 14 | Configure Git and project documentation. | Partial | README and docs written; no git history |
| 15 | Create initial API and frontend application. | Done |  |
| 16 | Test the initial application. | Done |  |

## Phase 2 — Database and backend

| # | Step | Status | Note |
|---|---|---|---|
| 17 | Design PostgreSQL database schema. | Done |  |
| 18 | Configure SQLAlchemy. | Done |  |
| 19 | Establish database connection. | Done |  |
| 20 | Create user table. | Done |  |
| 21 | Create organization table. | Done |  |
| 22 | Create project table. | Done |  |
| 23 | Create dataset table. | Done |  |
| 24 | Create analysis and model tables. | Done |  |
| 25 | Create experiment and report tables. | Done |  |
| 26 | Implement database migrations using Alembic. | Done |  |
| 27 | Build FastAPI application structure. | Done |  |
| 28 | Implement API versioning. | Done |  |
| 29 | Implement error handling. | Done |  |
| 30 | Implement logging. | Done |  |
| 31 | Build authentication APIs. | Done |  |
| 32 | Implement JWT authentication. | Done |  |
| 33 | Implement role-based access control. | Done |  |
| 34 | Build user profile APIs. | Done |  |
| 35 | Build project management APIs. | Done |  |
| 36 | Test backend endpoints. | Done |  |

## Phase 3 — Frontend and user experience

| # | Step | Status | Note |
|---|---|---|---|
| 37 | Design CAUSALMIND branding. | Partial | Minimal palette and CSS; no logo or brand work |
| 38 | Create design system and color palette. | Partial | Minimal palette and CSS; no logo or brand work |
| 39 | Design responsive application layout. | Partial | Fluid CSS; not tested on real devices |
| 40 | Build landing page. | Not done | Only a login/register page, no landing page |
| 41 | Build login and registration pages. | Done |  |
| 42 | Build dashboard. | Not done | No dashboard overview page |
| 43 | Build sidebar navigation. | Partial | Top tab bar, no sidebar |
| 44 | Build user profile page. | Not done | APIs exist; no UI pages |
| 45 | Build organization management. | Not done | APIs exist; no UI pages |
| 46 | Build project workspace. | Partial | First project auto-created; no project switcher |
| 47 | Build dataset management page. | Partial | Upload, list, preview only |
| 48 | Build analytics dashboard. | Not done | APIs exist (EDA, models); no UI |
| 49 | Build model management page. | Not done | APIs exist (EDA, models); no UI |
| 50 | Build causal analysis page. | Partial | Works; the Plotly forest chart did not render in my test because the CDN was blocked |
| 51 | Build AI investigation interface. | Done |  |
| 52 | Build experiment management page. | Partial | Sample-size calculator and list; creating experiments is API-only |
| 53 | Build reports page. | Partial | Generate and list; export via API |
| 54 | Connect frontend to backend APIs. | Done |  |
| 55 | Implement frontend validation and error states. | Partial | Errors shown as toasts; little field-level validation |
| 56 | Test responsive design. | Not done | Not tested |

## Phase 4 — Data ingestion and engineering

| # | Step | Status | Note |
|---|---|---|---|
| 57 | Design data ingestion architecture. | Done |  |
| 58 | Implement CSV upload. | Done |  |
| 59 | Implement Excel upload. | Done |  |
| 60 | Implement file validation. | Done |  |
| 61 | Implement file-size restrictions. | Done |  |
| 62 | Implement dataset storage. | Done |  |
| 63 | Detect dataset schemas. | Done |  |
| 64 | Detect column data types. | Done |  |
| 65 | Identify missing values. | Done |  |
| 66 | Identify duplicate records. | Done |  |
| 67 | Detect invalid values. | Done |  |
| 68 | Detect outliers. | Done |  |
| 69 | Implement missing-value treatment. | Done |  |
| 70 | Implement duplicate removal. | Done |  |
| 71 | Implement data transformation. | Done |  |
| 72 | Implement categorical encoding. | Done |  |
| 73 | Implement feature scaling. | Done |  |
| 74 | Implement feature engineering. | Done |  |
| 75 | Create reusable preprocessing pipelines. | Done |  |
| 76 | Generate data-quality reports. | Done |  |
| 77 | Store dataset metadata. | Done |  |
| 78 | Test the complete ingestion pipeline. | Done |  |

## Phase 5 — Data science and analytics engine

| # | Step | Status | Note |
|---|---|---|---|
| 79 | Implement automatic exploratory data analysis. | Done |  |
| 80 | Generate descriptive statistics. | Done |  |
| 81 | Calculate mean, median and mode. | Done |  |
| 82 | Calculate variance and standard deviation. | Done |  |
| 83 | Generate frequency distributions. | Done |  |
| 84 | Generate correlation matrices. | Done |  |
| 85 | Analyze categorical variables. | Done |  |
| 86 | Analyze numerical variables. | Done |  |
| 87 | Detect relationships between variables. | Done |  |
| 88 | Implement KPI generation. | Done |  |
| 89 | Implement business metric calculations. | Done |  |
| 90 | Generate histograms. | Done |  |
| 91 | Generate bar charts. | Done |  |
| 92 | Generate line charts. | Done |  |
| 93 | Generate scatter plots. | Done |  |
| 94 | Generate heatmaps. | Done |  |
| 95 | Generate distribution plots. | Done |  |
| 96 | Implement interactive Plotly visualizations. | Done |  |
| 97 | Build automated analytics summaries. | Done |  |
| 98 | Export analytical results. | Done |  |
| 99 | Validate analytics using benchmark datasets. | Done | Checked against numpy/scipy on iris and wine |

## Phase 6 — Machine-learning engine

| # | Step | Status | Note |
|---|---|---|---|
| 100 | Design ML pipeline architecture. | Done |  |
| 101 | Implement automatic problem-type detection. | Done |  |
| 102 | Implement feature selection. | Done |  |
| 103 | Implement train-test splitting. | Done |  |
| 104 | Implement cross-validation. | Done |  |
| 105 | Implement regression models. | Done |  |
| 106 | Implement classification models. | Done |  |
| 107 | Implement decision trees. | Done |  |
| 108 | Implement random forests. | Done |  |
| 109 | Implement gradient boosting. | Done |  |
| 110 | Implement XGBoost. | Done |  |
| 111 | Implement clustering. | Done |  |
| 112 | Implement time-series forecasting. | Done |  |
| 113 | Implement anomaly detection. | Done |  |
| 114 | Implement model hyperparameter tuning. | Done |  |
| 115 | Implement model comparison. | Done |  |
| 116 | Calculate accuracy, precision and recall. | Done |  |
| 117 | Calculate F1-score and ROC-AUC. | Done |  |
| 118 | Calculate MAE, MSE and RMSE. | Done |  |
| 119 | Implement model explainability using SHAP. | Done |  |
| 120 | Implement model versioning. | Done |  |
| 121 | Save trained models. | Done |  |
| 122 | Implement prediction APIs. | Done |  |
| 123 | Build model evaluation dashboards. | Partial | Metrics and curves via API; no dashboard UI |
| 124 | Test ML models. | Done |  |

## Phase 7 — Causal inference engine

| # | Step | Status | Note |
|---|---|---|---|
| 125 | Study causal inference fundamentals. | Done |  |
| 126 | Design causal inference architecture. | Done |  |
| 127 | Implement causal variable identification. | Done |  |
| 128 | Implement causal graph representation. | Done |  |
| 129 | Build directed acyclic graph visualization. | Partial | Graph validated and returned as JSON; no drawing |
| 130 | Define treatment variables. | Done |  |
| 131 | Define outcome variables. | Done |  |
| 132 | Identify potential confounders. | Done |  |
| 133 | Implement causal assumptions management. | Done |  |
| 134 | Implement causal relationship hypotheses. | Done |  |
| 135 | Implement backdoor adjustment. | Done |  |
| 136 | Implement propensity-score methods. | Done |  |
| 137 | Implement matching methods. | Done |  |
| 138 | Implement inverse probability weighting. | Done |  |
| 139 | Implement regression adjustment. | Done |  |
| 140 | Implement Difference-in-Differences. | Done |  |
| 141 | Implement instrumental-variable methods where appropriate. | Done |  |
| 142 | Implement treatment-effect estimation. | Done |  |
| 143 | Implement Average Treatment Effect. | Done |  |
| 144 | Implement Conditional Average Treatment Effect. | Done |  |
| 145 | Implement counterfactual analysis. | Done |  |
| 146 | Implement causal model validation. | Done |  |
| 147 | Implement sensitivity analysis. | Done |  |
| 148 | Implement uncertainty estimation. | Done |  |
| 149 | Compare causal estimation methods. | Done |  |
| 150 | Display causal analysis results. | Done |  |
| 151 | Build the causal intelligence dashboard. | Partial | Result page in the SPA; no dedicated dashboard |

## Phase 8 — AI investigation engine

| # | Step | Status | Note |
|---|---|---|---|
| 152 | Select and integrate an LLM provider. | Partial | Anthropic Messages API via httpx; tested only against a mocked transport, never a live key |
| 153 | Design AI investigation architecture. | Done |  |
| 154 | Build natural-language query interface. | Done |  |
| 155 | Implement dataset context generation. | Done |  |
| 156 | Implement AI-powered data investigation. | Done |  |
| 157 | Implement tool-calling architecture. | Done |  |
| 158 | Integrate analytics tools with AI. | Done |  |
| 159 | Integrate ML tools with AI. | Done |  |
| 160 | Integrate causal inference tools with AI. | Done |  |
| 161 | Implement retrieval-augmented generation. | Done |  |
| 162 | Implement document ingestion. | Done |  |
| 163 | Generate embeddings. | Partial | TF-IDF, not embeddings |
| 164 | Integrate pgvector. | Not done | Needs the pgvector extension; not used |
| 165 | Implement semantic search. | Partial | Lexical (TF-IDF) search, weak on paraphrase |
| 166 | Build evidence retrieval. | Done |  |
| 167 | Implement LangGraph workflows. | Not done | Plain tool loop instead; see architecture.md |
| 168 | Implement multi-step investigation. | Done |  |
| 169 | Implement AI-generated explanations. | Done |  |
| 170 | Implement evidence citations and provenance. | Done |  |
| 171 | Implement unsupported-claim checks. | Done |  |
| 172 | Implement investigation history. | Done |  |
| 173 | Generate investigation reports. | Partial | Investigations are stored and retrievable; not merged into report exports |
| 174 | Evaluate AI answer quality. | Partial | Claim audit only; no labelled benchmark of answer quality |

## Phase 9 — Simulation and experimentation

| # | Step | Status | Note |
|---|---|---|---|
| 175 | Design intervention management system. | Done |  |
| 176 | Create intervention definitions. | Done |  |
| 177 | Build what-if analysis. | Done |  |
| 178 | Implement scenario comparison. | Done |  |
| 179 | Implement intervention-effect simulation. | Done |  |
| 180 | Design experiment architecture. | Done |  |
| 181 | Implement A/B testing. | Done |  |
| 182 | Implement experiment groups. | Done |  |
| 183 | Implement sample-size calculations. | Done |  |
| 184 | Implement statistical significance testing. | Done |  |
| 185 | Implement confidence intervals. | Done |  |
| 186 | Implement experiment tracking. | Done |  |
| 187 | Implement experiment results dashboard. | Partial | Results via API and a table in the SPA |
| 188 | Compare predicted and observed outcomes. | Done |  |
| 189 | Implement intervention monitoring. | Partial | Intervention status and predicted-vs-observed; no ongoing monitoring |
| 190 | Build the experimentation lab. | Partial | Pieces exist; no single lab UI |

## Phase 10 — Advanced data engineering

| # | Step | Status | Note |
|---|---|---|---|
| 191 | Implement asynchronous background jobs. | Done |  |
| 192 | Integrate Redis. | Partial | Code written (worker.py, config); never run against a real Redis |
| 193 | Integrate Celery. | Partial | Code written (worker.py, config); never run against a real Redis |
| 194 | Implement scheduled data processing. | Partial | Report schedules only; no scheduled data processing |
| 195 | Build reusable ETL pipelines. | Partial | Reusable preprocessing pipelines; no general ETL |
| 196 | Implement incremental processing. | Not done | Not implemented |
| 197 | Implement pipeline monitoring. | Partial | Job table and status; no monitoring dashboard |
| 198 | Implement data lineage. | Done |  |
| 199 | Implement data versioning. | Done |  |
| 200 | Implement model and dataset provenance. | Done |  |
| 201 | Add SQL database connectors. | Not done | Not implemented |
| 202 | Add automated pipeline retry mechanisms. | Done |  |
| 203 | Implement job-status tracking. | Done |  |
| 204 | Optimize large-dataset processing. | Partial | Row caps, sampling, Parquet; no large-data benchmark |

## Phase 11 — SaaS product development

| # | Step | Status | Note |
|---|---|---|---|
| 205 | Implement multi-tenant architecture. | Done |  |
| 206 | Implement organization workspaces. | Done |  |
| 207 | Implement project permissions. | Done |  |
| 208 | Implement user invitations. | Done |  |
| 209 | Implement subscription-ready architecture. | Done |  |
| 210 | Implement usage tracking. | Done |  |
| 211 | Implement API usage limits. | Done |  |
| 212 | Implement notification system. | Done |  |
| 213 | Implement email notifications. | Partial | Outbox plus optional SMTP; SMTP never exercised |
| 214 | Implement report scheduling. | Done |  |
| 215 | Implement report downloads. | Done |  |
| 216 | Implement CSV and PDF exports. | Partial | CSV and HTML; PDF is print-to-PDF from the HTML |
| 217 | Implement audit logs. | Done |  |
| 218 | Implement account settings. | Partial | API only; no UI |
| 219 | Implement organization settings. | Partial | API only; no UI |
| 220 | Implement subscription and billing integration when ready. | Not done | Needs a payment provider account; plan field and quotas only |

## Phase 12 — Security and testing

| # | Step | Status | Note |
|---|---|---|---|
| 221 | Implement secure password hashing. | Done |  |
| 222 | Secure API endpoints. | Done |  |
| 223 | Validate uploaded files. | Done |  |
| 224 | Protect against SQL injection. | Done | ORM-parameterised queries; injection test included |
| 225 | Implement rate limiting. | Done |  |
| 226 | Secure secrets and environment variables. | Done |  |
| 227 | Implement tenant data isolation. | Done |  |
| 228 | Implement access-control testing. | Done |  |
| 229 | Implement unit testing. | Done |  |
| 230 | Implement API integration testing. | Done |  |
| 231 | Implement frontend testing. | Partial | One manual browser smoke run; not saved as an automated test |
| 232 | Implement ML pipeline testing. | Done |  |
| 233 | Implement causal engine testing. | Done |  |
| 234 | Implement AI evaluation testing. | Partial | Claim-audit tests; no quality benchmark |
| 235 | Implement end-to-end testing. | Partial | Browser smoke run was ad hoc |
| 236 | Perform performance testing. | Not done | Only incidental timings |
| 237 | Perform security testing. | Partial | Isolation, rate-limit, injection, upload tests; no penetration test |
| 238 | Fix bugs and regressions. | Done |  |

## Phase 13 — Deployment and production

| # | Step | Status | Note |
|---|---|---|---|
| 239 | Create Dockerfiles. | Partial | Files written; never built because no Docker daemon was available here |
| 240 | Configure Docker Compose. | Partial | Files written; never built because no Docker daemon was available here |
| 241 | Containerize frontend. | Partial | Frontend is served by the backend image, not a separate container |
| 242 | Containerize backend. | Partial | Files written; never built because no Docker daemon was available here |
| 243 | Configure PostgreSQL deployment. | Partial | Defined in compose; untested |
| 244 | Configure Redis deployment. | Partial | Defined in compose; untested |
| 245 | Set up cloud infrastructure. | Not done | Needs a cloud account and domain; not possible from here |
| 246 | Configure production environment variables. | Partial | .env.example written |
| 247 | Set up domain and HTTPS. | Not done | Needs a cloud account and domain; not possible from here |
| 248 | Deploy backend. | Not done | Needs a cloud account and domain; not possible from here |
| 249 | Deploy frontend. | Not done | Needs a cloud account and domain; not possible from here |
| 250 | Configure production database. | Not done | Needs a cloud account and domain; not possible from here |
| 251 | Configure file storage. | Not done | Needs a cloud account and domain; not possible from here |
| 252 | Implement CI/CD using GitHub Actions. | Partial | Workflow written; never run |
| 253 | Configure monitoring. | Not done | Only /health and JSON logs |
| 254 | Configure application logs. | Done | JSON request logs with request IDs |
| 255 | Implement backups. | Not done | Not implemented |
| 256 | Test production deployment. | Not done | Needs a cloud account and domain; not possible from here |

## Phase 14 — Research and final-year submission

| # | Step | Status | Note |
|---|---|---|---|
| 257 | Finalize research problem. | Not done | Research writing not done |
| 258 | Define research questions. | Not done | Research writing not done |
| 259 | Review related academic papers. | Not done | Research writing not done |
| 260 | Identify research gaps. | Not done | Research writing not done |
| 261 | Define hypotheses. | Not done | Research writing not done |
| 262 | Select benchmark datasets. | Done | breast cancer, diabetes, iris, wine, simulated known-truth data |
| 263 | Prepare experimental methodology. | Partial | Described in test-report.md |
| 264 | Establish baseline models. | Partial | Naive baseline and reference Ridge |
| 265 | Evaluate ML performance. | Done | Matches reference implementations |
| 266 | Evaluate causal estimation accuracy. | Done | Known-truth simulations; coverage measured |
| 267 | Evaluate AI investigation quality. | Not done | No answer-quality benchmark |
| 268 | Conduct ablation studies. | Partial | Scenario comparisons from the earlier prototype only |
| 269 | Compare results with baseline approaches. | Partial | Naive vs adjusted |
| 270 | Analyze experimental results. | Partial | In test-report.md and README |
| 271 | Prepare research paper. | Not done | Not written |
| 272 | Prepare project abstract. | Not done | Not written |
| 273 | Prepare SRS document. | Done | srs.md |
| 274 | Prepare system design document. | Partial | architecture.md |
| 275 | Prepare architecture diagrams. | Done | architecture.md |
| 276 | Prepare UML diagrams. | Partial | Flowchart only; no class or sequence diagrams |
| 277 | Prepare database ER diagram. | Done | er-diagram.md |
| 278 | Prepare test reports. | Done | test-report.md |
| 279 | Prepare final project report. | Not done | Needs you: report, slides, demo, viva |
| 280 | Prepare final-year presentation. | Not done | Needs you: report, slides, demo, viva |
| 281 | Prepare project demonstration. | Not done | Needs you: report, slides, demo, viva |
| 282 | Prepare viva questions and answers. | Not done | Needs you: report, slides, demo, viva |

## Phase 15 — Startup and product launch

| # | Step | Status | Note |
|---|---|---|---|
| 283 | Validate the product with potential customers. | Not done | Needs real customers, money or legal steps; not possible from here |
| 284 | Interview business analysts and decision-makers. | Not done | Needs real customers, money or legal steps; not possible from here |
| 285 | Identify the strongest initial use case. | Not done | Needs real customers, money or legal steps; not possible from here |
| 286 | Build a customer-focused MVP. | Not done | Needs real customers, money or legal steps; not possible from here |
| 287 | Create product website. | Not done | Needs real customers, money or legal steps; not possible from here |
| 288 | Create product documentation. | Partial | README and docs; no product documentation site |
| 289 | Define pricing strategy. | Partial | Free/pro quotas exist; no pricing research |
| 290 | Prepare customer onboarding. | Not done | Needs real customers, money or legal steps; not possible from here |
| 291 | Recruit pilot customers. | Not done | Needs real customers, money or legal steps; not possible from here |
| 292 | Collect product feedback. | Not done | Needs real customers, money or legal steps; not possible from here |
| 293 | Improve platform reliability. | Not done | Needs real customers, money or legal steps; not possible from here |
| 294 | Build customer support workflows. | Not done | Needs real customers, money or legal steps; not possible from here |
| 295 | Establish product analytics. | Not done | Needs real customers, money or legal steps; not possible from here |
| 296 | Launch the first public version. | Not done | Needs real customers, money or legal steps; not possible from here |
| 297 | Continue feature development. | Not done | Needs real customers, money or legal steps; not possible from here |
| 298 | Explore partnerships and funding. | Not done | Needs real customers, money or legal steps; not possible from here |
| 299 | Evaluate patent and intellectual-property opportunities. | Not done | Needs real customers, money or legal steps; not possible from here |
| 300 | Scale the product. | Not done | Needs real customers, money or legal steps; not possible from here |
