//! IndexedDB completion and optimistic ownership. A successful request alone is
//! never reported as a saved transaction. Browser events are owned until completion.
use crate::model::Result;
use std::{
    cell::RefCell,
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, Waker},
};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{Event, IdbDatabase, IdbRequest, IdbTransaction, IdbTransactionMode};

type State = Rc<RefCell<(Option<Result<JsValue>>, Option<Waker>)>>;
pub(crate) struct Wait(State);
impl Future for Wait {
    type Output = Result<JsValue>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.0.borrow_mut();
        if let Some(result) = state.0.take() {
            Poll::Ready(result)
        } else {
            state.1 = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}
fn finish(state: &State, result: Result<JsValue>) {
    let mut state = state.borrow_mut();
    state.0 = Some(result);
    if let Some(waker) = state.1.take() {
        waker.wake();
    }
}
pub(crate) fn error(value: JsValue) -> String {
    value
        .dyn_ref::<web_sys::DomException>()
        .map(|e| format!("{}: {}", e.name(), e.message()))
        .unwrap_or_else(|| {
            value
                .as_string()
                .unwrap_or_else(|| "Browser storage operation failed".into())
        })
}
pub(crate) struct RequestWait {
    request: IdbRequest,
    pub(crate) wait: Wait,
    _success: Closure<dyn FnMut(Event)>,
    _failure: Closure<dyn FnMut(Event)>,
}
impl RequestWait {
    pub(crate) fn new(request: &IdbRequest) -> Self {
        let state = State::default();
        let success = Closure::<dyn FnMut(Event)>::new({
            let state = state.clone();
            let request = request.clone();
            move |_| {
                finish(&state, request.result().map_err(error));
            }
        });
        let failure = Closure::<dyn FnMut(Event)>::new({
            let state = state.clone();
            let request = request.clone();
            move |_| {
                finish(
                    &state,
                    Err(request
                        .error()
                        .ok()
                        .flatten()
                        .map(|e| format!("{}: {}", e.name(), e.message()))
                        .unwrap_or_else(|| "IndexedDB request failed".into())),
                );
            }
        });
        request.set_onsuccess(Some(success.as_ref().unchecked_ref()));
        request.set_onerror(Some(failure.as_ref().unchecked_ref()));
        Self {
            request: request.clone(),
            wait: Wait(state),
            _success: success,
            _failure: failure,
        }
    }
}
impl Drop for RequestWait {
    fn drop(&mut self) {
        self.request.set_onsuccess(None);
        self.request.set_onerror(None);
    }
}
pub(crate) struct TransactionWait {
    transaction: IdbTransaction,
    pub(crate) wait: Wait,
    _complete: Closure<dyn FnMut(Event)>,
    _abort: Closure<dyn FnMut(Event)>,
}
impl TransactionWait {
    pub(crate) fn new(transaction: &IdbTransaction) -> Self {
        let state = State::default();
        let complete = Closure::<dyn FnMut(Event)>::new({
            let state = state.clone();
            move |_| {
                finish(&state, Ok(JsValue::UNDEFINED));
            }
        });
        let abort = Closure::<dyn FnMut(Event)>::new({
            let state = state.clone();
            let transaction = transaction.clone();
            move |_| {
                finish(
                    &state,
                    Err(transaction
                        .error()
                        .map(|e| format!("{}: {}", e.name(), e.message()))
                        .unwrap_or_else(|| {
                            "IndexedDB transaction aborted; changes were not saved".into()
                        })),
                );
            }
        });
        transaction.set_oncomplete(Some(complete.as_ref().unchecked_ref()));
        transaction.set_onabort(Some(abort.as_ref().unchecked_ref()));
        Self {
            transaction: transaction.clone(),
            wait: Wait(state),
            _complete: complete,
            _abort: abort,
        }
    }
}
impl Drop for TransactionWait {
    fn drop(&mut self) {
        self.transaction.set_oncomplete(None);
        self.transaction.set_onabort(None);
    }
}
struct Database(IdbDatabase);
impl Drop for Database {
    fn drop(&mut self) {
        self.0.close();
    }
}

async fn open() -> Result<Database> {
    let factory = web_sys::window()
        .ok_or("Browser window unavailable")?
        .indexed_db()
        .map_err(error)?
        .ok_or("IndexedDB unavailable")?;
    let request = factory
        .open_with_u32("metaclaw-rust-studio", 1)
        .map_err(error)?;
    let mut wait = RequestWait::new(request.unchecked_ref());
    let upgrade_error = Rc::new(RefCell::new(None));
    let upgrade = Closure::<dyn FnMut(Event)>::new({
        let request = request.clone();
        let failed = upgrade_error.clone();
        move |_| {
            let result = request
                .result()
                .map_err(error)
                .and_then(|v| v.dyn_into::<IdbDatabase>().map_err(error))
                .and_then(|db| {
                    db.create_object_store("workspaces")
                        .map(|_| ())
                        .map_err(error)
                });
            if let Err(error) = result {
                *failed.borrow_mut() = Some(error);
                if let Some(transaction) = request.transaction() {
                    let _ = transaction.abort();
                }
            }
        }
    });
    let blocked = Closure::<dyn FnMut(Event)>::new(move |_| {
        // A blocked open request is still live and cannot be cancelled. Keep
        // owning it until success/error, so a later database handle is closed.
        if let Some(document) = web_sys::window().and_then(|w| w.document())
            && let Ok(Some(status)) = document.query_selector("[role=status]")
        {
            status.set_text_content(Some("Browser storage is waiting for another tab to close its older database connection. Changes have not been saved."));
            let _ = status.set_attribute("class", "notice error");
        }
    });
    request.set_onupgradeneeded(Some(upgrade.as_ref().unchecked_ref()));
    request.set_onblocked(Some(blocked.as_ref().unchecked_ref()));
    let result = (&mut wait.wait).await;
    request.set_onupgradeneeded(None);
    request.set_onblocked(None);
    if let Some(error) = upgrade_error.borrow_mut().take() {
        return Err(error);
    }
    result?
        .dyn_into::<IdbDatabase>()
        .map(Database)
        .map_err(error)
}
pub async fn read() -> Result<Option<String>> {
    read_for("lens").await
}
pub async fn read_for(key: &'static str) -> Result<Option<String>> {
    let db = open().await?;
    let transaction =
        db.0.transaction_with_str_and_mode("workspaces", IdbTransactionMode::Readonly)
            .map_err(error)?;
    let mut complete = TransactionWait::new(&transaction);
    let request = transaction
        .object_store("workspaces")
        .map_err(error)?
        .get(&JsValue::from_str(key))
        .map_err(error)?;
    let mut request = RequestWait::new(&request);
    let value = (&mut request.wait).await?;
    (&mut complete.wait).await?;
    if value.is_undefined() {
        Ok(None)
    } else {
        value.as_string().map(Some).ok_or(
            "Saved workspace storage has an unsupported value; original bytes retained".into(),
        )
    }
}
/// Compare and write in one transaction. A second tab cannot silently replace
/// the workspace this tab originally opened. Failed writes preserve its old value.
pub async fn write(expected: Option<String>, serialized: String) -> Result<()> {
    write_for("lens", expected, serialized).await
}
pub async fn write_for(
    key: &'static str,
    expected: Option<String>,
    serialized: String,
) -> Result<()> {
    let db = open().await?;
    let transaction =
        db.0.transaction_with_str_and_mode("workspaces", IdbTransactionMode::Readwrite)
            .map_err(error)?;
    let mut complete = TransactionWait::new(&transaction);
    let store = transaction.object_store("workspaces").map_err(error)?;
    let request = store.get(&JsValue::from_str(key)).map_err(error)?;
    let cause = Rc::new(RefCell::new(None));
    let read = Closure::<dyn FnMut(Event)>::new({
        let request = request.clone();
        let cause = cause.clone();
        let transaction = transaction.clone();
        move |_| {
            let save = || -> Result<()> {
                let current = request.result().map_err(error)?;
                let matches = match &expected {
                    Some(expected) => current.as_string().as_ref() == Some(expected),
                    None => current.is_undefined(),
                };
                if !matches {
                    return Err("Another tab changed the saved workspace. Export this tab's work before reloading; no overwrite was saved.".into());
                }
                store
                    .put_with_key(&JsValue::from_str(&serialized), &JsValue::from_str(key))
                    .map_err(error)?;
                Ok(())
            };
            if let Err(error) = save() {
                *cause.borrow_mut() = Some(error);
                let _ = transaction.abort();
            }
        }
    });
    request.set_onsuccess(Some(read.as_ref().unchecked_ref()));
    let result = (&mut complete.wait).await;
    request.set_onsuccess(None);
    if let Some(cause) = cause.borrow_mut().take() {
        return Err(cause);
    }
    result.map(|_| ())
}
