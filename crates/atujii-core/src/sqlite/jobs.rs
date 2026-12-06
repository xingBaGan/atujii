use std::str::FromStr;

use async_trait::async_trait;
use atujii_proto::{Job, JobStatus, JobType, NewJob, new_uuid_v7, now_unix_ms};
use sqlx::{QueryBuilder, Row, Sqlite, sqlite::SqliteRow};

use crate::error::{CoreError, CoreResult};
use crate::sqlite::SqliteDatabase;
use crate::traits::JobQueue;

fn parse_enum<T>(field: &'static str, raw: String) -> CoreResult<T>
where
    T: FromStr<Err = String>,
{
    raw.parse::<T>()
        .map_err(|detail| CoreError::DecodeError { field, detail })
}

fn decode_job(row: &SqliteRow) -> CoreResult<Job> {
    let type_raw: String = row.try_get("job_type")?;
    let status_raw: String = row.try_get("status")?;
    let payload_raw: Option<String> = row.try_get("payload_json")?;
    let payload = match payload_raw {
        Some(s) if !s.trim().is_empty() => {
            Some(serde_json::from_str(&s).map_err(|e| CoreError::DecodeError {
                field: "jobs.payload_json",
                detail: e.to_string(),
            })?)
        }
        _ => None,
    };

    Ok(Job {
        id: row.try_get("id")?,
        asset_id: row.try_get("asset_id")?,
        job_type: parse_enum::<JobType>("jobs.job_type", type_raw)?,
        status: parse_enum::<JobStatus>("jobs.status", status_raw)?,
        priority: row.try_get("priority")?,
        attempts: row.try_get("attempts")?,
        max_attempts: row.try_get("max_attempts")?,
        payload,
        error_msg: row.try_get("error_msg")?,
        created_at: row.try_get("created_at")?,
        updated_at: row.try_get("updated_at")?,
    })
}

#[async_trait]
impl JobQueue for SqliteDatabase {
    async fn enqueue_job(&self, job: &NewJob) -> CoreResult<Job> {
        let now = now_unix_ms();
        let id = new_uuid_v7();
        let max_attempts = job.max_attempts.max(1);
        let payload_json = job.payload.as_ref().map(serde_json::to_string).transpose()?;

        sqlx::query(
            "INSERT INTO jobs (
                id, asset_id, job_type, status, priority, attempts, max_attempts,
                payload_json, error_msg, created_at, updated_at
             ) VALUES (?, ?, ?, 'pending', ?, 0, ?, ?, NULL, ?, ?)",
        )
        .bind(&id)
        .bind(&job.asset_id)
        .bind(job.job_type.as_str())
        .bind(job.priority)
        .bind(max_attempts)
        .bind(&payload_json)
        .bind(now)
        .bind(now)
        .execute(self.pool())
        .await?;

        Ok(Job {
            id,
            asset_id: job.asset_id.clone(),
            job_type: job.job_type,
            status: JobStatus::Pending,
            priority: job.priority,
            attempts: 0,
            max_attempts,
            payload: job.payload.clone(),
            error_msg: None,
            created_at: now,
            updated_at: now,
        })
    }

    async fn claim_next_job(&self, allowed_types: Option<&[JobType]>) -> CoreResult<Option<Job>> {
        if let Some(types) = allowed_types
            && types.is_empty()
        {
            return Ok(None);
        }

        // Acquire SQLite WAL write lock immediately so concurrent background workers never
        // double-claim the same pending job or deadlock upgrading a deferred read transaction.
        let mut tx = self.pool().begin_with("BEGIN IMMEDIATE").await?;

        let mut qb: QueryBuilder<Sqlite> =
            QueryBuilder::new("SELECT id FROM jobs WHERE status = 'pending'");
        if let Some(types) = allowed_types {
            qb.push(" AND job_type IN (");
            let mut sep = qb.separated(", ");
            for jt in types {
                sep.push_bind(jt.as_str());
            }
            qb.push(")");
        }
        qb.push(" ORDER BY priority DESC, created_at ASC, id ASC LIMIT 1");

        let candidate = qb.build().fetch_optional(&mut *tx).await?;
        let Some(row) = candidate else {
            tx.commit().await?;
            return Ok(None);
        };

        let job_id: String = row.try_get("id")?;
        let now = now_unix_ms();

        let updated = sqlx::query(
            "UPDATE jobs
             SET status = 'running', attempts = attempts + 1, updated_at = ?
             WHERE id = ? AND status = 'pending'",
        )
        .bind(now)
        .bind(&job_id)
        .execute(&mut *tx)
        .await?;

        if updated.rows_affected() != 1 {
            tx.commit().await?;
            return Ok(None);
        }

        let claimed = sqlx::query("SELECT * FROM jobs WHERE id = ?")
            .bind(&job_id)
            .fetch_one(&mut *tx)
            .await?;

        tx.commit().await?;
        Ok(Some(decode_job(&claimed)?))
    }

    async fn complete_job(&self, job_id: &str) -> CoreResult<bool> {
        let now = now_unix_ms();
        let res = sqlx::query(
            "UPDATE jobs
             SET status = 'succeeded', error_msg = NULL, updated_at = ?
             WHERE id = ? AND status = 'running'",
        )
        .bind(now)
        .bind(job_id)
        .execute(self.pool())
        .await?;

        Ok(res.rows_affected() > 0)
    }

    async fn fail_job(&self, job_id: &str, error_msg: &str, retryable: bool) -> CoreResult<Job> {
        let mut tx = self.pool().begin().await?;
        let row = sqlx::query("SELECT * FROM jobs WHERE id = ?")
            .bind(job_id)
            .fetch_optional(&mut *tx)
            .await?
            .ok_or_else(|| CoreError::NotFound(format!("job '{job_id}'")))?;

        let current = decode_job(&row)?;
        let next_status = if retryable && current.attempts < current.max_attempts {
            JobStatus::Pending
        } else {
            JobStatus::Failed
        };
        let now = now_unix_ms();

        sqlx::query("UPDATE jobs SET status = ?, error_msg = ?, updated_at = ? WHERE id = ?")
            .bind(next_status.as_str())
            .bind(error_msg)
            .bind(now)
            .bind(job_id)
            .execute(&mut *tx)
            .await?;

        let updated = sqlx::query("SELECT * FROM jobs WHERE id = ?")
            .bind(job_id)
            .fetch_one(&mut *tx)
            .await?;
        tx.commit().await?;

        decode_job(&updated)
    }

    async fn cancel_job(&self, job_id: &str) -> CoreResult<bool> {
        let now = now_unix_ms();
        let res = sqlx::query(
            "UPDATE jobs SET status = 'cancelled', updated_at = ?
             WHERE id = ? AND status IN ('pending', 'running')",
        )
        .bind(now)
        .bind(job_id)
        .execute(self.pool())
        .await?;

        Ok(res.rows_affected() > 0)
    }

    async fn requeue_stale_running_jobs(&self, older_than_ms: i64) -> CoreResult<u64> {
        let now = now_unix_ms();
        let cutoff = now - older_than_ms.max(0);
        let mut tx = self.pool().begin().await?;

        let requeued = sqlx::query(
            "UPDATE jobs
             SET status = 'pending',
                 error_msg = COALESCE(error_msg, 'requeued after stale worker timeout'),
                 updated_at = ?
             WHERE status = 'running' AND updated_at <= ? AND attempts < max_attempts",
        )
        .bind(now)
        .bind(cutoff)
        .execute(&mut *tx)
        .await?;

        let exhausted = sqlx::query(
            "UPDATE jobs
             SET status = 'failed',
                 error_msg = COALESCE(error_msg, 'exceeded max attempts after stale worker timeout'),
                 updated_at = ?
             WHERE status = 'running' AND updated_at <= ? AND attempts >= max_attempts",
        )
        .bind(now)
        .bind(cutoff)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(requeued.rows_affected() + exhausted.rows_affected())
    }

    async fn get_job(&self, job_id: &str) -> CoreResult<Option<Job>> {
        let row = sqlx::query("SELECT * FROM jobs WHERE id = ?")
            .bind(job_id)
            .fetch_optional(self.pool())
            .await?;

        row.as_ref().map(decode_job).transpose()
    }

    async fn list_jobs(
        &self,
        status: Option<JobStatus>,
        asset_id: Option<&str>,
        limit: usize,
    ) -> CoreResult<Vec<Job>> {
        let mut qb: QueryBuilder<Sqlite> = QueryBuilder::new("SELECT * FROM jobs WHERE 1=1");
        if let Some(st) = status {
            qb.push(" AND status = ").push_bind(st.as_str());
        }
        if let Some(aid) = asset_id {
            qb.push(" AND asset_id = ").push_bind(aid);
        }
        let limit = if limit == 0 { 100 } else { limit };
        qb.push(" ORDER BY priority DESC, created_at ASC LIMIT ")
            .push_bind(limit as i64);

        let rows = qb.build().fetch_all(self.pool()).await?;
        rows.iter().map(decode_job).collect()
    }
}
