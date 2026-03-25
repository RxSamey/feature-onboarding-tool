import streamlit as st
import pandas as pd
import datetime as dt
import json
from io import BytesIO

# Optional AI
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Feature Onboarding Portal ", layout="wide")

ALLOWED_DOMAINS = [""]  # keep empty for dev/test; add real domains later

STATUS_LIST = ["New", "Assigned", "In Testing", "Blocked", "Completed", "On Hold / Rejected"]

SEARCH_COLS_SMART = [
    "GSS POC",
    "Engg Spoc",
    "Feature Name",
    "Status",
    "Board",
    "Vertical",
    "Source type",
    "Month",
    "Year",
    "assigned_ops_owner",
    "request_id",
]

CORE_COLUMNS = [
    "Source type",
    "Source Link",
    "Request received date",
    "Month",
    "Year",
    "GSS POC",
    "Feature Name",
    "Status",
    "Board",
    "Vertical",
    "Completion Date",
    "Total No of Test Case from Engg",
    "Breakdown of Engg TC's<>GSS",
    "TCs Added newly by GSS",
    "Final Test Case Count",
    "Test Case Link",
    "Source doc (PRD / ERD / Bug Bash)",
    "Engg Spoc",
    "Created Date",
    "Launch Date",
    "Sign Off Doc",
    "QAi Used?",
    "Time Saving %",
    "Justification \n(If no)",
]

SYSTEM_COLUMNS = [
    "request_id",
    "assigned_ops_owner",
    "created_by",
    "created_at",
    "updated_at",
]

# Keeping workflow internally for compatibility (hidden from UI tables)
HIDDEN_INTERNAL_COLUMNS = ["workflow"]

WORKFLOW_MAP_COLUMNS = ["workflow", "ops_email", "ops_name", "team"]
USERS_COLUMNS = ["email", "name", "role"]  # role: LEAD/OPS
AUDIT_COLUMNS = ["timestamp", "request_id", "changed_by", "field", "old_value", "new_value"]


# =========================
# HELPERS
# =========================
def safe_str(x):
    return "" if x is None else str(x)


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def ensure_columns(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.fillna("")

    # Ensure required core/system columns exist
    df = ensure_columns(df, CORE_COLUMNS + SYSTEM_COLUMNS + HIDDEN_INTERNAL_COLUMNS)

    return df


def infer_month_year(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Request received date" not in df.columns:
        return df

    dates = pd.to_datetime(df["Request received date"], errors="coerce")

    if "Month" not in df.columns:
        df["Month"] = ""
    if "Year" not in df.columns:
        df["Year"] = ""

    for i in range(len(df)):
        if (not safe_str(df.at[i, "Month"]).strip()) or (not safe_str(df.at[i, "Year"]).strip()):
            d = dates.iloc[i]
            if pd.isna(d):
                continue
            df.at[i, "Month"] = d.strftime("%b")
            df.at[i, "Year"] = str(d.year)

    return df


def generate_request_id(df: pd.DataFrame) -> str:
    if df.empty or "request_id" not in df.columns:
        return "FR-000001"
    existing = df["request_id"].astype(str).tolist()
    nums = []
    for e in existing:
        if e.startswith("FR-"):
            try:
                nums.append(int(e.split("-")[1]))
            except:
                pass
    nxt = (max(nums) + 1) if nums else 1
    return f"FR-{nxt:06d}"


def append_audit(audit_df: pd.DataFrame, request_id: str, changed_by: str, field: str, old_val, new_val) -> pd.DataFrame:
    row = {
        "timestamp": now_iso(),
        "request_id": request_id,
        "changed_by": changed_by,
        "field": field,
        "old_value": safe_str(old_val),
        "new_value": safe_str(new_val),
    }
    return pd.concat([audit_df, pd.DataFrame([row])], ignore_index=True)


def update_field(df: pd.DataFrame, audit_df: pd.DataFrame, request_id: str, user_email: str, field: str, new_value):
    df = df.copy()
    idx = df.index[df["request_id"].astype(str) == str(request_id)].tolist()
    if not idx:
        return df, audit_df, False
    i = idx[0]

    if field not in df.columns:
        df[field] = ""

    old_value = safe_str(df.at[i, field])
    if safe_str(old_value) != safe_str(new_value):
        df.at[i, field] = new_value
        audit_df = append_audit(audit_df, request_id, user_email, field, old_value, new_value)

        df.at[i, "updated_at"] = now_iso()
        audit_df = append_audit(audit_df, request_id, user_email, "updated_at", "", df.at[i, "updated_at"])
        return df, audit_df, True

    return df, audit_df, False


def compute_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"total": 0, "completed": 0, "pending": 0, "blocked": 0,
                "status_count": {}, "vertical_count": {}, "board_count": {}}

    statuses = df["Status"].astype(str).str.lower()
    completed = (statuses == "completed").sum()
    blocked = (statuses == "blocked").sum()
    total = len(df)
    pending = total - completed

    return {
        "total": int(total),
        "completed": int(completed),
        "pending": int(pending),
        "blocked": int(blocked),
        "status_count": df["Status"].astype(str).value_counts().to_dict(),
        "vertical_count": df["Vertical"].astype(str).value_counts().to_dict(),
        "board_count": df["Board"].astype(str).value_counts().to_dict(),
    }


def show_kpis(metrics: dict, title: str):
    st.subheader(title)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Features", metrics["total"])
    c2.metric("Completed", metrics["completed"])
    c3.metric("Pending", metrics["pending"])
    c4.metric("Blocked", metrics["blocked"])


def show_counts(title: str, data: dict, max_items: int = 15):
    st.markdown(f"### {title}")
    if not data:
        st.info("No data")
        return
    items = sorted(data.items(), key=lambda x: x[1], reverse=True)[:max_items]
    st.dataframe(pd.DataFrame(items, columns=["Name", "Count"]), use_container_width=True, hide_index=True)


def hide_columns_for_ui(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = [c for c in df.columns if c not in HIDDEN_INTERNAL_COLUMNS]
    return df[cols]


def full_detail_view(df: pd.DataFrame):
    if df.empty:
        st.warning("No records to display.")
        return

    df = hide_columns_for_ui(df)

    for _, r in df.iterrows():
        rid = safe_str(r.get("request_id", "")).strip()
        feature = safe_str(r.get("Feature Name", "")).strip()
        status = safe_str(r.get("Status", "")).strip()
        ops = safe_str(r.get("assigned_ops_owner", "")).strip()

        title = f"{rid} | {feature} | {status} | OPS: {ops}"
        with st.expander(title, expanded=False):
            row_dict = {k: r.get(k, "") for k in df.columns}
            kv = pd.DataFrame(row_dict.items(), columns=["Field", "Value"])
            st.dataframe(kv, use_container_width=True, hide_index=True)


def smart_search(df: pd.DataFrame, query: str) -> pd.DataFrame:
    q = (query or "").strip().lower()
    if not q:
        return df.iloc[0:0]

    df = df.copy()
    df = ensure_columns(df, SEARCH_COLS_SMART)

    mask = pd.Series(False, index=df.index)
    for c in SEARCH_COLS_SMART:
        mask = mask | df[c].astype(str).str.lower().str.contains(q, na=False)
    return df[mask].copy()


def employee_search(df: pd.DataFrame, query: str) -> pd.DataFrame:
    q = (query or "").strip().lower()
    if not q:
        return df.iloc[0:0]

    df = df.copy()
    df = ensure_columns(df, ["GSS POC", "Engg Spoc", "assigned_ops_owner"])

    mask = (
        df["GSS POC"].astype(str).str.lower().str.contains(q, na=False)
        | df["Engg Spoc"].astype(str).str.lower().str.contains(q, na=False)
        | df["assigned_ops_owner"].astype(str).str.lower().str.contains(q, na=False)
    )
    return df[mask].copy()


def project_search(df: pd.DataFrame, query: str) -> pd.DataFrame:
    q = (query or "").strip().lower()
    if not q:
        return df.iloc[0:0]

    df = df.copy()
    df = ensure_columns(df, ["Feature Name", "request_id"])
    mask = (
        df["Feature Name"].astype(str).str.lower().str.contains(q, na=False)
        | df["request_id"].astype(str).str.lower().str.contains(q, na=False)
    )
    return df[mask].copy()


def show_assignees_for_project(df: pd.DataFrame):
    if df.empty:
        return
    gss = [x for x in df["GSS POC"].astype(str).tolist() if str(x).strip()]
    engg = [x for x in df["Engg Spoc"].astype(str).tolist() if str(x).strip()]
    ops = [x for x in df["assigned_ops_owner"].astype(str).tolist() if str(x).strip()]
    assignees = sorted(set(gss + engg + ops))
    if assignees:
        st.info("👥 Assignees involved: " + ", ".join(assignees))


# ✅ Auto-fill assignees from sheet data
def auto_fill_assignees(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = ensure_columns(df, ["assigned_ops_owner", "GSS POC", "Engg Spoc"])
    for i in range(len(df)):
        current = safe_str(df.at[i, "assigned_ops_owner"]).strip()
        if current:
            continue
        gss = safe_str(df.at[i, "GSS POC"]).strip()
        engg = safe_str(df.at[i, "Engg Spoc"]).strip()
        if gss:
            df.at[i, "assigned_ops_owner"] = gss
        elif engg:
            df.at[i, "assigned_ops_owner"] = engg
    return df


# =========================
# AI HELPERS (Optional)
# =========================
def get_openai_client(api_key: str):
    if not api_key:
        return None
    if OpenAI is None:
        st.warning("OpenAI SDK not installed. Run: pip install openai")
        return None
    return OpenAI(api_key=api_key)


def ai_generate_description(client, feature_name: str, notes: str) -> str:
    resp = client.responses.create(
        model="gpt-4o-mini",
        input=f"""
Write a clear feature description.

Feature Name: {feature_name}
Notes: {notes}

Return plain text.
"""
    )
    return resp.output_text.strip()


def ai_summarize(client, description: str) -> str:
    resp = client.responses.create(
        model="gpt-4o-mini",
        input=f"Summarize this feature request into 3 bullet points:\n\n{description}"
    )
    return resp.output_text.strip()


def ai_classify(client, feature_name: str, description: str) -> dict:
    resp = client.responses.create(
        model="gpt-4o-mini",
        input=f"""
Return JSON only.

Keys:
vertical: string
priority: one of [P0, P1, P2, P3]

Feature Name: {feature_name}
Description: {description}
"""
    )
    return json.loads(resp.output_text.strip())


# =========================
# FILE LOADERS
# =========================
def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame()

    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file, engine="openpyxl")
    return pd.DataFrame()


def df_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "data") -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return output.getvalue()


# =========================
# DEFAULT USERS / WORKFLOW
# =========================
def default_users_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"email": "scg@ext.uber.com", "name": "Sameer C G", "role": "LEAD"},
        {"email": "ops1@uber.com", "name": "Ops User 1", "role": "OPS"},
        {"email": "ops2@uber.com", "name": "Ops User 2", "role": "OPS"},
    ])


def default_workflow_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"workflow": "Payments", "ops_email": "ops1@uber.com", "ops_name": "Ops User 1", "team": "FinOps"},
        {"workflow": "KYC", "ops_email": "ops2@uber.com", "ops_name": "Ops User 2", "team": "RiskOps"},
    ])


# =========================
# SESSION INIT
# =========================
if "features_df" not in st.session_state:
    st.session_state["features_df"] = pd.DataFrame()
if "users_df" not in st.session_state:
    st.session_state["users_df"] = default_users_df()
if "workflow_df" not in st.session_state:
    st.session_state["workflow_df"] = default_workflow_df()
if "audit_df" not in st.session_state:
    st.session_state["audit_df"] = pd.DataFrame(columns=AUDIT_COLUMNS)
if "login_recorded" not in st.session_state:
    st.session_state["login_recorded"] = False


# =========================
# MAIN
# =========================
def main():
    st.title("✅ Feature Onboarding & Request Management Tool (Mode A)")

    with st.sidebar:
        st.header("Login")
        user_email = st.text_input("Email", placeholder="your.name@uber.com").strip()

        st.divider()
        st.header("Role Selection")
        ui_role = st.selectbox("Select Role", ["Lead", "Ops", "Employee"], index=2)

        st.divider()
        st.header("AI Assist (Optional)")
        openai_key = st.text_input("Paste OpenAI API Key", type="password", placeholder="Optional")

        st.divider()
        st.header("Upload Data")
        uploaded_features = st.file_uploader("Upload Feature Requests (CSV/XLSX)", type=["csv", "xlsx", "xls"])
        uploaded_users = st.file_uploader("Upload Users (CSV/XLSX) - optional", type=["csv", "xlsx", "xls"])
        uploaded_workflow = st.file_uploader("Upload Workflow Mapping (CSV/XLSX) - optional", type=["csv", "xlsx", "xls"])

        st.divider()
        if st.button("🔄 Reset Session"):
            st.session_state["features_df"] = pd.DataFrame()
            st.session_state["users_df"] = default_users_df()
            st.session_state["workflow_df"] = default_workflow_df()
            st.session_state["audit_df"] = pd.DataFrame(columns=AUDIT_COLUMNS)
            st.session_state["login_recorded"] = False
            st.rerun()

    if not user_email:
        st.info("Enter your email in sidebar to continue.")
        st.stop()

    if not any(user_email.lower().endswith(d) for d in ALLOWED_DOMAINS):
        st.error("Access denied. Please use organization email.")
        st.stop()

    # Load uploads into session
    if uploaded_features is not None:
        df = load_uploaded_file(uploaded_features)
        df = normalize(df)
        df = infer_month_year(df)

        if df["request_id"].astype(str).str.strip().eq("").all():
            for i in range(len(df)):
                df.at[i, "request_id"] = f"FR-{(i+1):06d}"

        # ✅ AUTO fill employees for feature assignment
        df = auto_fill_assignees(df)

        st.session_state["features_df"] = df

    if uploaded_users is not None:
        udf = load_uploaded_file(uploaded_users)
        if not udf.empty:
            udf.columns = [c.strip() for c in udf.columns]
            udf = ensure_columns(udf.fillna(""), USERS_COLUMNS)
            udf["role"] = udf["role"].astype(str).str.upper()
            st.session_state["users_df"] = udf

    if uploaded_workflow is not None:
        wdf = load_uploaded_file(uploaded_workflow)
        if not wdf.empty:
            wdf.columns = [c.strip() for c in wdf.columns]
            wdf = ensure_columns(wdf.fillna(""), WORKFLOW_MAP_COLUMNS)
            st.session_state["workflow_df"] = wdf

    features_df = st.session_state["features_df"]
    workflow_df = st.session_state["workflow_df"]

    if features_df.empty:
        st.info("⬅️ Upload Feature Requests export (CSV/XLSX) to start dashboard.")
        st.stop()

    # Role mapping
    role = {"Lead": "LEAD", "Ops": "OPS", "Employee": "EMPLOYEE"}[ui_role]
    st.success(f"Logged in as: {role}")

    # Record login
    if not st.session_state["login_recorded"]:
        audit_df = st.session_state["audit_df"]
        audit_df = append_audit(audit_df, "-", user_email, "LOGIN", "", f"role={role}")
        st.session_state["audit_df"] = audit_df
        st.session_state["login_recorded"] = True

    audit_df = st.session_state["audit_df"]
    client = get_openai_client(openai_key) if openai_key else None

    tabs = st.tabs([
        "Dashboard/Search",
        "Create Request (Lead)",
        "Assign/Reassign (Lead)",
        "Ops Update",
        "Feature Assignment",
        "Audit & Export",
    ])

    # =======================
    # TAB 1: Dashboard/Search
    # =======================
    with tabs[0]:
        st.subheader("🔍 Search Dashboard")

        search_type = st.radio("Search Mode", ["Smart Search", "Employee", "Project"], horizontal=True)
        query = st.text_input("Search", placeholder="employee / feature / board / vertical / status / FR-000001")

        if not query:
            metrics_all = compute_metrics(features_df)
            show_kpis(metrics_all, "Overall Summary (All Records)")
            c1, c2, c3 = st.columns(3)
            with c1:
                show_counts("Status Wise", metrics_all["status_count"])
            with c2:
                show_counts("Vertical Wise", metrics_all["vertical_count"])
            with c3:
                show_counts("Board Wise", metrics_all["board_count"])
        else:
            if search_type == "Smart Search":
                results = smart_search(features_df, query)
            elif search_type == "Employee":
                results = employee_search(features_df, query)
            else:
                results = project_search(features_df, query)

            st.success(f"✅ Matches Found: {len(results)}")
            metrics = compute_metrics(results)
            show_kpis(metrics, f"Summary: {search_type} | {query}")

            if search_type == "Project":
                show_assignees_for_project(results)

            st.markdown("### 📌 Matching Records")
            st.dataframe(hide_columns_for_ui(results), use_container_width=True)

            st.markdown("### ✅ Full Detail View")
            full_detail_view(results)

            st.download_button(
                "⬇️ Download Search Results CSV",
                data=hide_columns_for_ui(results).to_csv(index=False).encode("utf-8"),
                file_name="search_results.csv",
                mime="text/csv",
            )

    # =======================
    # TAB 2: Create Request (LEAD ONLY)
    # =======================
    with tabs[1]:
        if role != "LEAD":
            st.info("Only LEAD can create requests.")
        else:
            st.subheader("➕ Create Feature Request")
            workflow_list = sorted(set(workflow_df["workflow"].astype(str).tolist())) if not workflow_df.empty else []

            with st.form("create_form"):
                feature_name = st.text_input("Feature Name *")
                status = st.selectbox("Status", ["Yet to start", "Requirement Anaysis", "Test Case Design", "Dry run 1 Execution", "Dry run 2 Execution", "On-Hold from Engg", "Pending for Engg Review", "Ready for Onboarding", "Deprecated", "Ops required", "Launch - yet to start", "Launch - Inprogress", "Launch - Completed", "Adhoc - Yet to start", "Adhoc - In progress", "Adhoc - completed", "Test case addition - Inprogress", "Test case addition - Completed", "Onboarded", "Retesting the bugs", "Awaiting response from Engg to onboard", "KT Done to TET"])
                board = st.text_input("Board")
                source_type = st.selectbox("Source type", ["Slack", "JIRA", "Email", "Manual"])
                source_link = st.text_input("Source Link")
                vertical = st.text_input("Vertical")
                status = st.selectbox("Status", STATUS_LIST, index=0)
                gss_poc = st.text_input("GSS POC")
                engg_spoc = st.text_input("Engg Spoc")
                request_date = st.date_input("Request received date", value=dt.date.today())
                completion_date = st.date_input("Completion Date", value=dt.date.today())
                notes = st.text_area("Feature Notes (for AI optional)")
                submitted = st.form_submit_button("Create")

            if submitted:
                if not feature_name.strip():
                    st.error("Feature Name is mandatory.")
                    st.stop()

                df = features_df.copy()
                rid = generate_request_id(df)

                month = request_date.strftime("%b")
                year = str(request_date.year)

                assigned_ops_owner = ""
                if workflow and not workflow_df.empty:
                    eligible = workflow_df[workflow_df["workflow"].astype(str) == workflow]
                    if not eligible.empty:
                        assigned_ops_owner = safe_str(eligible.iloc[0]["ops_email"]).strip()

                new_row = {c: "" for c in (CORE_COLUMNS + SYSTEM_COLUMNS + HIDDEN_INTERNAL_COLUMNS)}
                new_row.update({
                    "request_id": rid,
                    "workflow": workflow,
                    "assigned_ops_owner": assigned_ops_owner,
                    "Source type": source_type,
                    "Source Link": source_link,
                    "Request received date": str(request_date),
                    "Month": month,
                    "Year": year,
                    "GSS POC": gss_poc,
                    "Feature Name": feature_name,
                    "Status": status,
                    "Board": board,
                    "Vertical": vertical,
                    "Completion Date": str(completion_date),
                    "Engg Spoc": engg_spoc,
                    "created_by": user_email,
                    "created_at": now_iso(),
                    "updated_at": now_iso(),
                })

                df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                df = auto_fill_assignees(df)

                audit_df = append_audit(audit_df, rid, user_email, "CREATE", "", "Created request")

                st.session_state["features_df"] = df
                st.session_state["audit_df"] = audit_df
                st.success(f"✅ Created request: {rid}")

    # ==================================
    # TAB 3: Assign/Reassign (LEAD ONLY)
    # ==================================
    with tabs[2]:
        if role != "LEAD":
            st.info("Only LEAD can assign/reassign.")
        else:
            st.subheader("👤 Assign / Reassign")
            df = features_df.copy()

            rid = st.selectbox("Select Request ID", sorted(df["request_id"].astype(str).tolist()))
            row = df[df["request_id"].astype(str) == rid].iloc[0]

            st.write("Feature:", row.get("Feature Name", ""))
            st.write("Current OPS:", row.get("assigned_ops_owner", ""))

            assignee_email = st.text_input("Assign Ops Owner (email)", value=row.get("assigned_ops_owner", ""))

            if st.button("✅ Update Assignment"):
                if not assignee_email.strip():
                    st.error("Ops Owner email required.")
                    st.stop()

                df, audit_df, _ = update_field(df, audit_df, rid, user_email, "assigned_ops_owner", assignee_email.strip())

                current_status = safe_str(df[df["request_id"].astype(str) == rid].iloc[0]["Status"]).strip()
                if current_status in ["", "New"]:
                    df, audit_df, _ = update_field(df, audit_df, rid, user_email, "Status", "Assigned")

                df = auto_fill_assignees(df)

                st.session_state["features_df"] = df
                st.session_state["audit_df"] = audit_df
                st.success("✅ Assignment updated")

    # =======================
    # TAB 4: Ops Update (OPS ONLY)
    # =======================
    with tabs[3]:
        if role != "OPS":
            st.info("Only OPS can update tickets assigned to them.")
        else:
            st.subheader("🧪 Ops Update")
            df = features_df.copy()

            my_df = df[df["assigned_ops_owner"].astype(str).str.lower() == user_email.lower()].copy()
            if my_df.empty:
                st.warning("No records assigned to you.")
                st.stop()

            rid = st.selectbox("Select Request ID", sorted(my_df["request_id"].astype(str).tolist()))
            row = df[df["request_id"].astype(str) == rid].iloc[0]

            with st.form("ops_update_form"):
                new_status = st.selectbox(
                    "Update Status",
                    STATUS_LIST,
                    index=STATUS_LIST.index(row.get("Status", "New")) if row.get("Status", "New") in STATUS_LIST else 0
                )
                submitted_ops = st.form_submit_button("Submit Update")

            if submitted_ops:
                df2 = df.copy()
                df2, audit_df, _ = update_field(df2, audit_df, rid, user_email, "Status", new_status)

                df2 = auto_fill_assignees(df2)

                st.session_state["features_df"] = df2
                st.session_state["audit_df"] = audit_df
                st.success("✅ Updated successfully")

    # =======================
    # TAB 5: Feature Assignment 
    # =======================
    with tabs[4]:
        st.subheader("📌 Feature Assignment")

        df = features_df.copy()
        df = ensure_columns(df, ["assigned_ops_owner", "request_id", "Feature Name", "Status", "Board", "Vertical"])
        df = auto_fill_assignees(df)

        df["assigned_ops_owner"] = df["assigned_ops_owner"].astype(str).fillna("").str.strip()

        assigned_df = df[df["assigned_ops_owner"] != ""].copy()
        if assigned_df.empty:
            st.warning("No employee values found in sheet (GSS POC / Engg Spoc empty).")
            st.stop()

        workload = (
            assigned_df.groupby("assigned_ops_owner")["request_id"]
            .nunique()
            .reset_index()
            .rename(columns={"request_id": "Total Projects"})
            .sort_values(by="Total Projects", ascending=True)
        )

        st.markdown("### ✅ Employee Workload Summary")
        st.dataframe(workload, use_container_width=True, hide_index=True)

        selected_emp = st.selectbox("Select Employee", workload["assigned_ops_owner"].tolist())
        emp_df = assigned_df[assigned_df["assigned_ops_owner"] == selected_emp].copy()

        st.markdown("### 📌 Feature List for Employee")
        st.dataframe(hide_columns_for_ui(emp_df), use_container_width=True)

        st.markdown("### ✅ Full Detail View")
        full_detail_view(emp_df)

    # =======================
    # TAB 6: Audit & Export
    # =======================
    with tabs[5]:
        st.subheader("🧾 Audit Log & Export")
        audit_df = st.session_state["audit_df"]
        st.dataframe(audit_df.sort_values(by="timestamp", ascending=False), use_container_width=True)

        st.markdown("### ⬇️ Download Updated Data")
        updated_df = st.session_state["features_df"].copy()

        ordered_cols = [c for c in CORE_COLUMNS if c in updated_df.columns] + [c for c in SYSTEM_COLUMNS if c in updated_df.columns]
        rest = [c for c in updated_df.columns if c not in ordered_cols]
        updated_df = updated_df[ordered_cols + rest]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                "⬇️ Download Updated CSV",
                data=updated_df.to_csv(index=False).encode("utf-8"),
                file_name="feature_requests_updated.csv",
                mime="text/csv",
            )
        with col2:
            excel_bytes = df_to_excel_bytes(updated_df, sheet_name="feature_requests")
            st.download_button(
                "⬇️ Download Updated Excel",
                data=excel_bytes,
                file_name="feature_requests_updated.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with col3:
            st.download_button(
                "⬇️ Download Audit Log CSV",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name="audit_log.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
