//! FilmCraft Pro: the Assistant panel's settings (which model it asks and how careful it is).
//! Only the person changes them, in the panel: `prefs.set` and `prefs.reset` refuse this section,
//! so an agent cannot point the assistant at another server. API keys are never kept here; they
//! live in the system's credential store.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AssistantPrefs {
    /// `ollama`, `lmStudio`, `local` (another OpenAI-style server here), `anthropic`, `openai`,
    /// `cloud` (another OpenAI-style service).
    pub provider: String,
    /// The API root for `local` and `cloud`, or a changed address for the others ("" = default).
    pub base_url: String,
    pub model: String,
    /// Send screenshots to the model (it must read images).
    pub vision: bool,
    /// Ask before every change, not only before writing files.
    pub confirm_all: bool,
    /// Most model requests in one turn.
    pub max_steps: u32,
}

impl Default for AssistantPrefs {
    fn default() -> Self {
        Self { provider: "ollama".into(), base_url: String::new(), model: String::new(), vision: false, confirm_all: false, max_steps: 40 }
    }
}
