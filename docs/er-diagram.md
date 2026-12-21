# Entity-relationship diagram

Generated from the SQLAlchemy models (`backend/app/models/all.py`).

```mermaid
erDiagram
    users ||--o{ audit_logs : "user_id"
    organizations ||--o{ audit_logs : "org_id"
    organizations ||--o{ invitations : "org_id"
    organizations ||--o{ jobs : "org_id"
    users ||--o{ memberships : "user_id"
    organizations ||--o{ memberships : "org_id"
    users ||--o{ notifications : "user_id"
    organizations ||--o{ notifications : "org_id"
    organizations ||--o{ projects : "org_id"
    users ||--o{ projects : "created_by"
    organizations ||--o{ usage_events : "org_id"
    users ||--o{ usage_events : "user_id"
    datasets ||--o{ datasets : "parent_id"
    users ||--o{ datasets : "created_by"
    projects ||--o{ datasets : "project_id"
    organizations ||--o{ datasets : "org_id"
    projects ||--o{ documents : "project_id"
    organizations ||--o{ documents : "org_id"
    projects ||--o{ interventions : "project_id"
    organizations ||--o{ interventions : "org_id"
    organizations ||--o{ report_schedules : "org_id"
    projects ||--o{ report_schedules : "project_id"
    organizations ||--o{ reports : "org_id"
    projects ||--o{ reports : "project_id"
    users ||--o{ reports : "created_by"
    organizations ||--o{ analyses : "org_id"
    projects ||--o{ analyses : "project_id"
    datasets ||--o{ analyses : "dataset_id"
    users ||--o{ analyses : "created_by"
    interventions ||--o{ experiments : "intervention_id"
    projects ||--o{ experiments : "project_id"
    users ||--o{ experiments : "created_by"
    organizations ||--o{ experiments : "org_id"
    datasets ||--o{ investigations : "dataset_id"
    organizations ||--o{ investigations : "org_id"
    users ||--o{ investigations : "created_by"
    projects ||--o{ investigations : "project_id"
    projects ||--o{ ml_models : "project_id"
    organizations ||--o{ ml_models : "org_id"
    datasets ||--o{ ml_models : "dataset_id"
    users ||--o{ ml_models : "created_by"
    email_outbox {
        INTEGER id PK
        VARCHAR to
        VARCHAR subject
        TEXT body
        BOOLEAN sent
        TEXT error
        DATETIME created_at
    }
    organizations {
        INTEGER id PK
        VARCHAR name
        VARCHAR slug
        VARCHAR plan
        JSON settings
        DATETIME created_at
    }
    users {
        INTEGER id PK
        VARCHAR email
        VARCHAR full_name
        VARCHAR hashed_password
        BOOLEAN is_active
        BOOLEAN is_superuser
        VARCHAR job_title
        DATETIME created_at
    }
    audit_logs {
        INTEGER id PK
        INTEGER org_id
        INTEGER user_id
        VARCHAR action
        VARCHAR entity
        INTEGER entity_id
        JSON detail
        DATETIME created_at
    }
    invitations {
        INTEGER id PK
        INTEGER org_id
        VARCHAR email
        VARCHAR role
        VARCHAR token
        DATETIME expires_at
        BOOLEAN accepted
        DATETIME created_at
    }
    jobs {
        INTEGER id PK
        INTEGER org_id
        VARCHAR kind
        VARCHAR status
        INTEGER attempts
        JSON payload
        JSON result
        TEXT error
        DATETIME started_at
        DATETIME finished_at
        DATETIME created_at
    }
    memberships {
        INTEGER id PK
        INTEGER user_id
        INTEGER org_id
        VARCHAR role
        DATETIME created_at
    }
    notifications {
        INTEGER id PK
        INTEGER user_id
        INTEGER org_id
        VARCHAR title
        TEXT body
        BOOLEAN read
        DATETIME created_at
    }
    projects {
        INTEGER id PK
        INTEGER org_id
        VARCHAR name
        TEXT description
        INTEGER created_by
        BOOLEAN archived
        DATETIME created_at
    }
    usage_events {
        INTEGER id PK
        INTEGER org_id
        INTEGER user_id
        VARCHAR kind
        INTEGER amount
        DATETIME created_at
    }
    datasets {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        VARCHAR name
        VARCHAR original_filename
        VARCHAR storage_path
        INTEGER n_rows
        INTEGER n_cols
        VARCHAR sha256
        INTEGER version
        INTEGER parent_id
        JSON lineage
        JSON schema_info
        JSON quality
        INTEGER created_by
        DATETIME created_at
    }
    documents {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        VARCHAR title
        TEXT text
        JSON chunks
        DATETIME created_at
    }
    interventions {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        VARCHAR name
        VARCHAR treatment
        TEXT description
        FLOAT cost_per_unit
        FLOAT efficacy
        FLOAT value_per_outcome
        FLOAT predicted_effect
        FLOAT predicted_sd
        VARCHAR status
        DATETIME created_at
    }
    report_schedules {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        VARCHAR title
        INTEGER every_hours
        JSON recipients
        DATETIME last_run_at
        BOOLEAN active
        DATETIME created_at
    }
    reports {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        VARCHAR title
        VARCHAR kind
        JSON content
        INTEGER created_by
        DATETIME created_at
    }
    analyses {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        INTEGER dataset_id
        VARCHAR kind
        VARCHAR name
        JSON config
        JSON result
        VARCHAR status
        INTEGER created_by
        DATETIME created_at
    }
    experiments {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        INTEGER intervention_id
        VARCHAR name
        TEXT hypothesis
        VARCHAR metric
        VARCHAR metric_type
        JSON groups
        JSON design
        VARCHAR status
        JSON observations
        JSON result
        JSON predicted_vs_observed
        INTEGER created_by
        DATETIME created_at
    }
    investigations {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        INTEGER dataset_id
        TEXT question
        TEXT answer
        JSON steps
        JSON evidence
        JSON claim_checks
        VARCHAR engine
        INTEGER created_by
        DATETIME created_at
    }
    ml_models {
        INTEGER id PK
        INTEGER org_id
        INTEGER project_id
        INTEGER dataset_id
        VARCHAR name
        INTEGER version
        VARCHAR task
        VARCHAR algorithm
        VARCHAR target
        JSON features
        JSON metrics
        JSON comparison
        JSON explanation
        VARCHAR artifact_path
        BOOLEAN is_active
        INTEGER created_by
        DATETIME created_at
    }
```
