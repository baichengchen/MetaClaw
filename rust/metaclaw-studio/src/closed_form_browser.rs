//! Reader state and explicit exports; no numerical solver is launched here.
use super::*;
const KEY:&str="metahz.closed-form.state.v1";
pub(super) fn initial()->Value {
    window().local_storage().ok().flatten().and_then(|s|s.get_item(KEY).ok().flatten())
        .and_then(|raw|serde_json::from_str(&raw).ok())
        .filter(|v:&Value|v["schema"]=="metaclaw.closed-form-state/1")
        .unwrap_or_else(crate::closed_form::initial_state)
}
fn event(target:&Element,action:&str,value:Option<String>)->Value {
    json!({"action":action,"parameter":target.get_attribute("data-parameter"),
        "value":value.or_else(||target.get_attribute("data-value")),
        "entryId":target.get_attribute("data-entry-id")})
}
fn apply(app:&Shared,event:Value)->Result<()> {
    let mut a=app.borrow_mut();
    let next=crate::closed_form::apply(&a.closed_form,&event)?;
    a.closed_form=next;
    if let Some(s)=window().local_storage().map_err(|_|"Reader storage unavailable")? {
        s.set_item(KEY,&a.closed_form.to_string()).map_err(|_|"Reader settings could not be saved")?;
    }
    a.render();Ok(())
}
pub(super) fn edit(app:&Shared,target:&Element,kind:&str)->bool {
    if let Some(key)=target.get_attribute("data-cf-numeric") {
        let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value).or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value)).unwrap_or_default();
        let mut a=app.borrow_mut();
        if key=="formula" {if kind=="change" {if text.is_empty(){a.closed_calculator=Default::default();}else if let Err(e)=a.closed_calculator.select(&text){a.closed_calculator.error=Some(e);}a.render();}}
        else {if let Err(e)=a.closed_calculator.edit(&key,&text){a.closed_calculator.error=Some(e);}if let Ok(Some(out))=a.root.query_selector("[data-cf-numeric-output]"){out.set_inner_html("<p>Inputs changed. Calculate to update.</p>");}}
        return true;
    }
    let Some(action)=target.get_attribute("data-action").filter(|s|s.starts_with("closed-form-")) else{return false;};
    // Commit text on change so a rerender does not steal typing focus.
    if kind!="change" {return true;}
    let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value)
        .or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value));
    if let Err(error)=apply(app,event(target,&action,text)) {
        let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();
    }
    true
}
pub(super) fn handle(app:Shared,action:&str,target:&Element)->Result<()> {
    if action=="closed-form-export" {
        let request=json!({"document":target.get_attribute("data-document"),
            "entryId":target.get_attribute("data-entry-id"),
            "action":app.borrow().closed_form["action"],
            "format":target.get_attribute("data-format").unwrap_or_else(||app.borrow().closed_form["format"].as_str().unwrap_or("yaml").into())});
        let exported=crate::closed_form::export(&request)?;
        let mut a=app.borrow_mut();a.prepare_download(exported["text"].as_str().ok_or("Export text missing")?,exported["name"].as_str().ok_or("Export filename missing")?)?;
        a.render();Ok(())
    }else{apply(&app,event(target,action,None))}
}
