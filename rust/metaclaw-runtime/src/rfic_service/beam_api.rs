//! Durable analytical beam facade. The project source and numerical controller
//! share one RFIC namespace lease; returned beams keep their frozen revision.
use super::*;
use std::time::Duration;
impl Service {
    fn beams(&self) -> Result<&beam_jobs::Jobs> {
        self.beam
            .as_ref()
            .ok_or("Array analytical owner is not open".into())
    }
    fn beams_mut(&mut self) -> Result<&mut beam_jobs::Jobs> {
        self.beam
            .as_mut()
            .ok_or("Array analytical owner is not open".into())
    }
    pub fn busy(&self) -> bool {
        self.beam.as_ref().is_some_and(beam_jobs::Jobs::busy)
    }
    pub fn poll(&mut self) -> Result<()> {
        self.beams_mut()?.poll()
    }
    pub fn begin_close(&mut self) -> Value {
        self.beam
            .as_mut()
            .map(beam_jobs::Jobs::begin_close)
            .unwrap_or_else(|| json!({"cleanup_verified":true,"controller_active":false}))
    }
    pub fn close_receipt(&self) -> Value {
        self.beam
            .as_ref()
            .map(beam_jobs::Jobs::receipt)
            .unwrap_or_else(|| json!({"cleanup_verified":true,"controller_active":false}))
    }
    pub fn close_bounded(&mut self, timeout: Duration) -> Result<Value> {
        self.beams_mut()?.close_bounded(timeout)
    }
    pub fn submit_beam(&mut self, design_id: &str, request: &Value) -> Result<Value> {
        self.writable()?;
        beam_jobs::original_request(request)?;
        if let Some(job) = self.beams()?.duplicate(design_id, request)? {
            return Ok(job);
        }
        let project_id = canonical_project_id(design_id)?;
        let p = self.design(project_id, request["revision_id"].as_str())?["project"].clone();
        self.beams_mut()?.submit(p, request.clone())
    }
    pub fn beam_request(&self, key: &str) -> Result<Value> {
        let value = self.beams()?.request(key)?;
        self.beam_input(s(&value["job"]["job_id"]))?;
        Ok(value)
    }
    pub fn beam_history(&self) -> Result<Value> {
        Ok(self.beams()?.history())
    }
    pub fn beam_job(&self, run: &str) -> Result<Value> {
        self.beams()?.status(run)
    }
    pub fn beam_input(&self, run: &str) -> Result<Value> {
        let input = self.beams()?.input(run)?;
        let p = &input["project"];
        let owned = self.design(
            s(&p["project_id"]),
            p["revision"]["design_revision_id"].as_str(),
        )?;
        if owned["project"] != *p {
            return Err(
                "Saved analytical input differs from its canonical immutable revision".into(),
            );
        }
        Ok(input)
    }
    pub fn beam_result(&self, run: &str) -> Result<Value> {
        self.beam_input(run)?;
        self.beams()?.result(run)
    }
    pub fn beam_results(&self, design_id: &str) -> Result<Value> {
        canonical_project_id(design_id)?;
        let mut results = Vec::new();
        for job in self.beam_history()?["jobs"]
            .as_array()
            .ok_or("Invalid analytical history")?
        {
            if job["design_id"] == design_id && job["state"] == "succeeded" {
                results.push(self.beam_result(s(&job["job_id"]))?)
            }
        }
        Ok(json!({"results":results}))
    }
    pub fn cancel_beam(&mut self, run: &str) -> Result<Value> {
        self.beams_mut()?.cancel(run)
    }
    pub fn beam_artifacts(&self, run: &str) -> Result<Value> {
        self.beam_input(run)?;
        let mut names = vec!["request.yaml", "job.json"];
        if self.beam_job(run)?["state"] == "succeeded" {
            self.beam_result(run)?;
            names.push("result.yaml");
        }
        Ok(
            json!({"job_id":run,"artifacts":names.into_iter().map(|name|json!({"name":name,"path":name})).collect::<Vec<_>>()}),
        )
    }
    pub fn beam_artifact(&self, run: &str, name: &str) -> Result<(Vec<u8>, String)> {
        let input = self.beam_input(run)?;
        let value = match name {
            "request.yaml" => {
                json!({"job_id":run,"project":input["project"],"mode":input["submission"]["mode"],"beam":input["beam"]})
            }
            "job.json" => {
                return Ok((
                    serde_json::to_vec(&self.beam_job(run)?).map_err(|e| e.to_string())?,
                    "application/json".into(),
                ));
            }
            "result.yaml" => {
                let mut result = self.beam_result(run)?;
                for key in ["result_id", "job_id", "created_at"] {
                    result.as_object_mut().unwrap().remove(key);
                }
                json!({"job_id":run,"design_id":input["project"]["design_id"],"design_revision_id":input["submission"]["revision_id"],"result":result,"elapsed_seconds":self.beam_job(run)?["execution"]["elapsed_seconds"]})
            }
            _ => return Err("Unknown analytical array artifact".into()),
        };
        let encoded = metaclaw_contracts::yaml_output::encode(&value, MAX_DOCUMENT as usize)
            .map_err(|e| e.to_string())?;
        Ok((encoded.into_bytes(), "application/yaml".into()))
    }
}
