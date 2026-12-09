//! The schematic edit session: a project's documents in a `metaclaw_kicad::Session`, its models kept up to
//! date from the change journals, and library documents for placing new symbols.

use std::collections::BTreeMap;

use metaclaw_kicad::{Document, NetChanges, Session, Step, TreeCommand};
use serde::Serialize;

use crate::edit::command::SchCommand;
use crate::edit::plan::{self, Ctx};
use crate::error::SchError;
use crate::model::Schematic;
use crate::netlist::{Netlist, build_netlist};
use crate::project::{Project, normalize_path};
use crate::uuid::UuidSource;

/// What the last model refresh read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RefreshStats {
    /// Schematic documents whose journal had entries.
    pub documents: usize,
    /// Top-level items read again (the rest of each model was kept).
    pub items_read: usize,
    /// Documents read completely because their journal was trimmed.
    pub full_reads: usize,
}

/// A schematic project open for editing.
pub struct SchEditor {
    session: Session,
    project: Project,
    positions: BTreeMap<String, u64>,
    libraries: BTreeMap<String, Document>,
    project_name: String,
    last: RefreshStats,
}

fn edit_err(e: metaclaw_kicad::EditError) -> SchError {
    SchError::new(e.to_string())
}

impl SchEditor {
    /// Open a project: `docs` are (project-relative path, document) pairs of its `.kicad_sch` files.
    pub fn open<I>(root_file: &str, docs: I) -> Result<SchEditor, SchError>
    where
        I: IntoIterator<Item = (String, Document)>,
    {
        let mut session = Session::new();
        let mut files = BTreeMap::new();
        let mut positions = BTreeMap::new();
        for (path, doc) in docs {
            let key = normalize_path(&path)
                .ok_or_else(|| SchError::in_file("the path is not usable", &path))?;
            let sch = Schematic::read(&doc).map_err(|e| SchError::in_file(e.message, &key))?;
            positions.insert(key.clone(), doc.journal_end());
            files.insert(key.clone(), sch);
            session
                .open(key.clone(), doc)
                .map_err(|e| SchError::in_file(e.to_string(), &key))?;
        }
        let project = Project::from_schematics(root_file, files)?;
        let stem = project.root_file.rsplit('/').next().unwrap_or("");
        let stem = stem.strip_suffix(".kicad_sch").unwrap_or(stem).to_string();
        let project_name = project
            .files
            .values()
            .flat_map(|s| s.symbols.iter())
            .flat_map(|s| s.instances.iter())
            .map(|i| i.project.clone())
            .next()
            .unwrap_or(stem);
        Ok(SchEditor {
            session,
            project,
            positions,
            libraries: BTreeMap::new(),
            project_name,
            last: RefreshStats::default(),
        })
    }

    /// Make a symbol library (`.kicad_sym`) available to `AddSymbol` under its nickname (as in the project's
    /// sym-lib-table). Libraries are read, never edited.
    pub fn add_library(&mut self, nickname: &str, doc: Document) -> Result<(), SchError> {
        if doc.head(doc.root()) != Some("kicad_symbol_lib") {
            return Err(SchError::new(format!(
                "{nickname} is not a symbol library (kicad_symbol_lib)"
            )));
        }
        self.libraries.insert(nickname.to_string(), doc);
        Ok(())
    }

    pub fn library(&self, nickname: &str) -> Option<&Document> {
        self.libraries.get(nickname)
    }

    /// The project's models and hierarchy, as of the last step.
    pub fn project(&self) -> &Project {
        &self.project
    }

    pub fn schematic(&self, file: &str) -> Option<&Schematic> {
        self.project.files.get(file)
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn document(&self, file: &str) -> Option<&Document> {
        self.session.document(file)
    }

    /// The name written in new symbols' `(instances (project ..))`.
    pub fn project_name(&self) -> &str {
        &self.project_name
    }

    /// The netlist of the project as it is now.
    pub fn netlist(&self) -> Netlist {
        build_netlist(&self.project)
    }

    /// The bytes to write for a file.
    pub fn serialize(&self, file: &str) -> Result<Vec<u8>, SchError> {
        self.session.serialize(file).map_err(edit_err)
    }

    /// Files whose text differs from their last save.
    pub fn dirty_files(&self) -> Vec<String> {
        self.session.dirty_documents()
    }

    pub fn mark_saved(&mut self, file: &str) -> Result<(), SchError> {
        self.session.mark_saved(file).map_err(edit_err)
    }

    pub fn last_refresh(&self) -> RefreshStats {
        self.last
    }

    /// The undoable command for `cmd` without running it, for a caller that keeps its own history over
    /// these documents (it must call `refresh` with the step's documents afterwards).
    pub fn command(
        &self,
        cmd: &SchCommand,
        uuids: &mut dyn UuidSource,
    ) -> Result<TreeCommand, SchError> {
        let ctx = Ctx {
            project: &self.project,
            docs: self.session.documents(),
            libraries: &self.libraries,
            project_name: &self.project_name,
        };
        let plan = ctx.plan(cmd, uuids)?;
        if plan.edits.is_empty() {
            return Err(SchError::new(format!(
                "{}: the command changes nothing",
                plan.label
            )));
        }
        let docs: Vec<&str> = plan.docs.iter().map(String::as_str).collect();
        let edits = plan.edits;
        Ok(TreeCommand::new(plan.label, &docs, move |rec| {
            plan::run(rec, &edits)
        }))
    }

    /// Run a command as one undo step and bring the models up to date.
    pub fn execute(
        &mut self,
        cmd: &SchCommand,
        uuids: &mut dyn UuidSource,
    ) -> Result<Step, SchError> {
        let c = self.command(cmd, uuids)?;
        let step = self.session.execute(Box::new(c)).map_err(edit_err)?;
        if let Err(e) = self.refresh(&step.documents) {
            // The edit left a project whose hierarchy cannot be built: take it back.
            let _ = self.session.undo();
            let _ = self.refresh(&step.documents);
            return Err(e);
        }
        Ok(step)
    }

    pub fn undo(&mut self) -> Result<Step, SchError> {
        let step = self.session.undo().map_err(edit_err)?;
        self.refresh(&step.documents)?;
        Ok(step)
    }

    pub fn redo(&mut self) -> Result<Step, SchError> {
        let step = self.session.redo().map_err(edit_err)?;
        self.refresh(&step.documents)?;
        Ok(step)
    }

    /// Collect the following commands into one undo step (a drag).
    pub fn begin_group(&mut self, label: &str) -> Result<(), SchError> {
        self.session.begin_group(label).map_err(edit_err)
    }

    pub fn end_group(&mut self) -> Result<Option<Step>, SchError> {
        self.session.end_group().map_err(edit_err)
    }

    /// Revert the open group's commands and drop it.
    pub fn cancel_group(&mut self) -> Result<(), SchError> {
        let touched = self.session.cancel_group().map_err(edit_err)?;
        self.refresh(&touched)?;
        Ok(())
    }

    /// Read the journal of each named document and update its model (only the items the journal names),
    /// then the hierarchy.
    pub fn refresh(&mut self, documents: &[String]) -> Result<RefreshStats, SchError> {
        let mut stats = RefreshStats::default();
        for key in documents {
            let (Some(doc), Some(sch)) =
                (self.session.document(key), self.project.files.get_mut(key))
            else {
                continue;
            };
            let pos = self.positions.get(key).copied().unwrap_or(0);
            match doc.journal_since(pos) {
                Ok(entries) => {
                    if entries.is_empty() {
                        continue;
                    }
                    stats.documents += 1;
                    stats.items_read += sch.refresh(doc, &NetChanges::of(entries));
                }
                Err(_) => {
                    stats.documents += 1;
                    stats.full_reads += 1;
                    *sch = Schematic::read(doc).map_err(|e| SchError::in_file(e.message, key))?;
                }
            }
            self.positions.insert(key.clone(), doc.journal_end());
        }
        self.last = stats;
        if stats.documents > 0 {
            self.project.rebuild_hierarchy()?;
        }
        Ok(stats)
    }
}
