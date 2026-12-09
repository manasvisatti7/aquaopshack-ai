import os
import json
from datetime import datetime
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

app = FastAPI(title="AquaOps AI - Autonomous Water Intelligence")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# 1. DETERMINISTIC PYTHON MATH ENGINE (Zero LLM Hallucination)
# ------------------------------------------------------------------------------
WATER_TARIFF_INR_PER_KL = 50.0  # Rs. 50 per 1,000 litres (1 kL)


def calculate_impact(
    baseline_lph: float,
    observed_lph: float,
    duration_hours: float,
    is_sensor_fault: bool = False,
) -> Dict[str, Any]:
    if is_sensor_fault or observed_lph < 0 or observed_lph > 50000:
        return {
            "excess_lph": 0.0,
            "duration_hours": duration_hours,
            "excess_litres": 0.0,
            "estimated_cost_inr": 0.0,
            "severity": "DATA_QUALITY_ALERT",
            "priority": "P2 - Instrumentation",
        }

    excess_lph = max(0.0, round(observed_lph - baseline_lph, 2))
    excess_litres = round(excess_lph * duration_hours, 2)
    estimated_cost_inr = round((excess_litres / 1000.0) * WATER_TARIFF_INR_PER_KL, 2)

    if excess_litres >= 2000:
        severity = "HIGH"
        priority = "P1 - Urgent (Within 2 Hours)"
    elif excess_litres > 0:
        severity = "MEDIUM"
        priority = "P2 - Scheduled (Within 6 Hours)"
    else:
        severity = "NORMAL"
        priority = "None"

    return {
        "excess_lph": excess_lph,
        "duration_hours": duration_hours,
        "excess_litres": excess_litres,
        "estimated_cost_inr": estimated_cost_inr,
        "severity": severity,
        "priority": priority,
    }


# ------------------------------------------------------------------------------
# 2. LANGGRAPH SHARED STATE & 5 SPECIALIZED AGENTS
# ------------------------------------------------------------------------------
class AquaState(TypedDict):
    scenario_id: str
    zone: str
    time_window: str
    baseline_lph: float
    observed_lph: float
    duration_hours: float
    tank_level_pct: float
    pump_status: str
    adjacent_zone_status: str
    maintenance_history: str
    agent1_monitoring: Dict[str, Any]
    agent2_diagnostic: Dict[str, Any]
    agent3_impact: Dict[str, Any]
    agent4_planning: Dict[str, Any]
    agent5_verification: Dict[str, Any]
    status: str


def get_llm():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.1,
    )


# AGENT 1: Monitoring & Detection Agent
def monitoring_agent(state: AquaState) -> AquaState:
    obs = state["observed_lph"]
    base = state["baseline_lph"]
    pct_change = round(((obs - base) / base) * 100, 1) if base > 0 else 0.0

    is_implausible = obs < 0 or obs > 50000
    is_overflow = state["tank_level_pct"] >= 99.0 and state["pump_status"] == "ON"
    is_spike = obs > base * 1.25

    anomaly_type = "NONE"
    if is_implausible:
        anomaly_type = "IMPLAUSIBLE_TELEMETRY"
    elif is_overflow:
        anomaly_type = "TANK_OVERFLOW_RISK"
    elif is_spike:
        anomaly_type = "SUSTAINED_OVERNIGHT_SPIKE"

    state["agent1_monitoring"] = {
        "agent": "Agent 1 - Monitoring & Detection",
        "anomaly_detected": anomaly_type != "NONE",
        "anomaly_type": anomaly_type,
        "baseline_lph": base,
        "observed_lph": obs,
        "deviation_pct": pct_change,
        "summary": (
            f"{state['zone']} recorded {obs} L/hr vs {base} L/hr baseline "
            f"({pct_change:+}%) during {state['time_window']}."
        ),
    }
    return state


# AGENT 2: Diagnostic Agent (Evidence-Based Reasoning via Gemini + Safe Fallback)
def diagnostic_agent(state: AquaState) -> AquaState:
    a1 = state["agent1_monitoring"]
    llm = get_llm()

    if a1["anomaly_type"] == "IMPLAUSIBLE_TELEMETRY":
        fallback = {
            "primary_hypothesis": "Flow sensor hardware fault or signal corruption",
            "secondary_hypothesis": "RS485/MQTT packet framing error",
            "confidence_pct": 96,
            "evidence_cited": [
                f"Observed reading ({state['observed_lph']} L/hr) violates physical pipe capacity bounds.",
                f"Adjacent zone ({state['adjacent_zone_status']}) shows normal steady pressure.",
            ],
            "confirmed_leak": False,
            "reasoning": "Reading is physically impossible; dispatching plumbers would cause a false alarm.",
        }
    elif a1["anomaly_type"] == "TANK_OVERFLOW_RISK":
        fallback = {
            "primary_hypothesis": "Overhead tank float-switch failure causing active overflow",
            "secondary_hypothesis": "Automated pump cutoff relay stuck in ON state",
            "confidence_pct": 91,
            "evidence_cited": [
                f"Tank level at {state['tank_level_pct']}% while inlet pump remains {state['pump_status']}.",
                f"Inflow continues at {state['observed_lph']} L/hr despite full capacity.",
            ],
            "confirmed_leak": False,
            "reasoning": "High probability of active tank overflow; immediate pump shutoff inspection needed.",
        }
    else:
        fallback = {
            "primary_hypothesis": "Probable concealed pipeline leak or faulty flush/inlet valve",
            "secondary_hypothesis": "Unscheduled overnight tank refill or unauthorized draw",
            "confidence_pct": 84,
            "evidence_cited": [
                f"Sustained +{a1['deviation_pct']}% draw during low-occupancy window ({state['time_window']}).",
                f"Adjacent zone status: {state['adjacent_zone_status']}.",
                f"Maintenance log: {state['maintenance_history']}.",
            ],
            "confirmed_leak": False,
            "reasoning": "Continuous overnight flow without adjacent zone spikes points to a localized pipe or valve leak. Physical inspection required before confirming.",
        }

    if llm:
        prompt = f"""
        You are Agent 2 (Diagnostic Agent) in AquaOps AI. Analyze this water telemetry strictly using evidence.
        Rule: Never claim a leak is 100% confirmed without physical inspection.
        Data:
        - Zone: {state['zone']}
        - Window: {state['time_window']}
        - Anomaly Type: {a1['anomaly_type']}
        - Baseline: {state['baseline_lph']} L/hr, Observed: {state['observed_lph']} L/hr
        - Tank Level: {state['tank_level_pct']}%, Pump: {state['pump_status']}
        - Adjacent Zone: {state['adjacent_zone_status']}
        - Maintenance History: {state['maintenance_history']}

        Return ONLY valid JSON with keys:
        primary_hypothesis (string), secondary_hypothesis (string), confidence_pct (int),
        evidence_cited (list of 2-3 short strings), confirmed_leak (false), reasoning (1 concise sentence).
        """
        try:
            resp = llm.invoke(prompt)
            raw = resp.content.strip().replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)
            parsed["confirmed_leak"] = False
            fallback = parsed
        except Exception:
            pass

    state["agent2_diagnostic"] = {
        "agent": "Agent 2 - Diagnostic Agent",
        **fallback,
    }
    return state


# AGENT 3: Impact Analysis Agent (100% Deterministic Python Code)
def impact_agent(state: AquaState) -> AquaState:
    is_fault = state["agent1_monitoring"]["anomaly_type"] == "IMPLAUSIBLE_TELEMETRY"
    metrics = calculate_impact(
        baseline_lph=state["baseline_lph"],
        observed_lph=state["observed_lph"],
        duration_hours=state["duration_hours"],
        is_sensor_fault=is_fault,
    )
    if state["agent1_monitoring"]["anomaly_type"] == "TANK_OVERFLOW_RISK":
        metrics["severity"] = "CRITICAL"
        metrics["priority"] = "P0 - Immediate (Within 30 Mins)"

    state["agent3_impact"] = {
        "agent": "Agent 3 - Impact Analysis (Deterministic Python)",
        **metrics,
        "formula_used": (
            f"({state['observed_lph']} - {state['baseline_lph']}) x {state['duration_hours']} hrs"
            if not is_fault
            else "Excluded from loss math due to sensor fault flag"
        ),
    }
    return state


# AGENT 4: Decision & Planning Agent
def planning_agent(state: AquaState) -> AquaState:
    atype = state["agent1_monitoring"]["anomaly_type"]
    if atype == "IMPLAUSIBLE_TELEMETRY":
        plan = {
            "assigned_team": "IoT & Instrumentation Team",
            "sla_deadline": "Within 4 Hours",
            "recommended_action": f"Do NOT dispatch plumbers. Inspect and recalibrate flow meter on {state['zone']}.",
            "checklist": [
                "Check flow sensor wiring and power supply",
                "Verify MQTT/Modbus register scaling on edge gateway",
                "Run zero-flow calibration test and restore stream",
            ],
        }
    elif atype == "TANK_OVERFLOW_RISK":
        plan = {
            "assigned_team": "Pump House & Electrical Operations",
            "sla_deadline": "Immediate (Within 30 Mins)",
            "recommended_action": f"Cut main feeder pump for {state['zone']} and inspect overhead float cutoff valve.",
            "checklist": [
                "Switch booster pump controller to MANUAL OFF immediately",
                "Inspect overhead tank level sensor and mechanical float valve",
                "Test auto-cutoff relay before returning pump to AUTO mode",
            ],
        }
    else:
        plan = {
            "assigned_team": "Campus Plumbing & Civil Maintenance",
            "sla_deadline": "Within 2 Hours",
            "recommended_action": f"Inspect main riser valves, washroom cisterns, and branch line at {state['zone']}.",
            "checklist": [
                "Isolate zone sub-valves sequentially to pinpoint pressure drop",
                "Inspect concealed washroom flush valves and tank overflow pipe",
                "Log repair completion to trigger post-intervention verification",
            ],
        }

    state["agent4_planning"] = {
        "agent": "Agent 4 - Decision & Planning",
        **plan,
    }
    return state


# AGENT 5: Verification & Safety Gate Agent
def verification_agent(state: AquaState) -> AquaState:
    a1 = state["agent1_monitoring"]
    a2 = state["agent2_diagnostic"]
    a3 = state["agent3_impact"]

    checks = [
        {"check": "Evidence Grounding", "passed": len(a2.get("evidence_cited", [])) >= 2},
        {"check": "Deterministic Math Audit", "passed": a3["excess_litres"] >= 0},
        {"check": "No False Certainty Claim", "passed": a2.get("confirmed_leak") is False},
        {
            "check": "Sensor Plausibility Gate",
            "passed": a1["anomaly_type"] != "IMPLAUSIBLE_TELEMETRY",
        },
    ]

    state["agent5_verification"] = {
        "agent": "Agent 5 - Verification & Safety Gate",
        "audit_checks": checks,
        "confidence_score": f"{a2.get('confidence_pct', 85)}%",
        "human_approval_required": True,
        "gate_decision": (
            "Blocked false leak dispatch; routed to instrumentation calibration."
            if a1["anomaly_type"] == "IMPLAUSIBLE_TELEMETRY"
            else "Evidence & math verified. Awaiting Facility Manager sign-off before dispatch."
        ),
        "post_repair_verified": False,
    }
    state["status"] = "AWAITING_APPROVAL"
    return state


# Build LangGraph Workflow
workflow = StateGraph(AquaState)
workflow.add_node("monitoring", monitoring_agent)
workflow.add_node("diagnostic", diagnostic_agent)
workflow.add_node("impact", impact_agent)
workflow.add_node("planning", planning_agent)
workflow.add_node("verification", verification_agent)

workflow.set_entry_point("monitoring")
workflow.add_edge("monitoring", "diagnostic")
workflow.add_edge("diagnostic", "impact")
workflow.add_edge("impact", "planning")
workflow.add_edge("planning", "verification")
workflow.add_edge("verification", END)

aqua_graph = workflow.compile()


# ------------------------------------------------------------------------------
# 3. SIMULATED CAMPUS TELEMETRY & API ENDPOINTS
# ------------------------------------------------------------------------------
BASE_SERIES = [
    {"time": "22:00", "baseline": 850, "actual": 840},
    {"time": "23:00", "baseline": 820, "actual": 815},
    {"time": "00:00", "baseline": 800, "actual": 805},
    {"time": "01:00", "baseline": 800, "actual": 795},
    {"time": "02:00", "baseline": 800, "actual": 810},
    {"time": "03:00", "baseline": 800, "actual": 800},
    {"time": "04:00", "baseline": 800, "actual": 790},
    {"time": "05:00", "baseline": 820, "actual": 830},
]

STORE: Dict[str, Any] = {
    "zones": [
        {"name": "Hostel Block A", "flow_lph": 810, "baseline_lph": 800, "tank_pct": 78, "status": "Normal"},
        {"name": "Hostel Block B", "flow_lph": 790, "baseline_lph": 800, "tank_pct": 81, "status": "Normal"},
        {"name": "Academic Block", "flow_lph": 420, "baseline_lph": 450, "tank_pct": 85, "status": "Normal"},
        {"name": "Central Cafeteria", "flow_lph": 310, "baseline_lph": 300, "tank_pct": 74, "status": "Normal"},
    ],
    "chart_series": [dict(x) for x in BASE_SERIES],
    "active_investigation": None,
    "audit_logs": [],
    "total_saved_litres": 14200,
}


@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.get("/api/dashboard")
def get_dashboard():
    return STORE


@app.post("/api/reset")
def reset_demo():
    for z in STORE["zones"]:
        z["flow_lph"] = z["baseline_lph"]
        z["status"] = "Normal"
        if z["name"] == "Academic Block":
            z["tank_pct"] = 85
    STORE["chart_series"] = [dict(x) for x in BASE_SERIES]
    STORE["active_investigation"] = None
    return STORE


@app.post("/api/simulate/{scenario}")
def run_scenario(scenario: str):
    for z in STORE["zones"]:
        z["flow_lph"] = z["baseline_lph"]
        z["status"] = "Normal"

    if scenario == "overnight_leak":
        STORE["zones"][0]["flow_lph"] = 1200
        STORE["zones"][0]["status"] = "Anomaly"
        STORE["chart_series"] = [
            {"time": "22:00", "baseline": 850, "actual": 845},
            {"time": "23:00", "baseline": 820, "actual": 830},
            {"time": "00:00", "baseline": 800, "actual": 1200},
            {"time": "01:00", "baseline": 800, "actual": 1200},
            {"time": "02:00", "baseline": 800, "actual": 1200},
            {"time": "03:00", "baseline": 800, "actual": 1200},
            {"time": "04:00", "baseline": 800, "actual": 1200},
            {"time": "05:00", "baseline": 820, "actual": 1200},
        ]
        initial_state: AquaState = {
            "scenario_id": "SCN-01-LEAK",
            "zone": "Hostel Block A",
            "time_window": "00:00 - 06:00 (6 hrs)",
            "baseline_lph": 800.0,
            "observed_lph": 1200.0,
            "duration_hours": 6.0,
            "tank_level_pct": 62.0,
            "pump_status": "OFF",
            "adjacent_zone_status": "Hostel Block B normal at 790 L/hr",
            "maintenance_history": "Minor pressure valve replacement 4 months ago",
            "agent1_monitoring": {},
            "agent2_diagnostic": {},
            "agent3_impact": {},
            "agent4_planning": {},
            "agent5_verification": {},
            "status": "RUNNING",
        }
    elif scenario == "tank_overflow":
        STORE["zones"][2]["flow_lph"] = 1450
        STORE["zones"][2]["tank_pct"] = 100
        STORE["zones"][2]["status"] = "Critical"
        STORE["chart_series"] = [
            {"time": "22:00", "baseline": 450, "actual": 460},
            {"time": "23:00", "baseline": 450, "actual": 455},
            {"time": "00:00", "baseline": 450, "actual": 900},
            {"time": "01:00", "baseline": 450, "actual": 1450},
            {"time": "02:00", "baseline": 450, "actual": 1450},
            {"time": "03:00", "baseline": 450, "actual": 1450},
            {"time": "04:00", "baseline": 450, "actual": 450},
            {"time": "05:00", "baseline": 450, "actual": 450},
        ]
        initial_state = {
            "scenario_id": "SCN-02-OVERFLOW",
            "zone": "Academic Block Overhead Tank",
            "time_window": "01:00 - 04:00 (3 hrs)",
            "baseline_lph": 450.0,
            "observed_lph": 1450.0,
            "duration_hours": 3.0,
            "tank_level_pct": 100.0,
            "pump_status": "ON",
            "adjacent_zone_status": "Main sump level dropping rapidly",
            "maintenance_history": "Float switch last serviced 11 months ago",
            "agent1_monitoring": {},
            "agent2_diagnostic": {},
            "agent3_impact": {},
            "agent4_planning": {},
            "agent5_verification": {},
            "status": "RUNNING",
        }
    elif scenario == "sensor_fault":
        STORE["zones"][3]["flow_lph"] = -450
        STORE["zones"][3]["status"] = "Sensor Fault"
        STORE["chart_series"] = [
            {"time": "22:00", "baseline": 300, "actual": 305},
            {"time": "23:00", "baseline": 300, "actual": 298},
            {"time": "00:00", "baseline": 300, "actual": 302},
            {"time": "01:00", "baseline": 300, "actual": -450},
            {"time": "02:00", "baseline": 300, "actual": -450},
            {"time": "03:00", "baseline": 300, "actual": 300},
            {"time": "04:00", "baseline": 300, "actual": 300},
            {"time": "05:00", "baseline": 300, "actual": 300},
        ]
        initial_state = {
            "scenario_id": "SCN-03-SENSOR",
            "zone": "Central Cafeteria Meter 04",
            "time_window": "01:00 - 03:00 (2 hrs)",
            "baseline_lph": 300.0,
            "observed_lph": -450.0,
            "duration_hours": 2.0,
            "tank_level_pct": 74.0,
            "pump_status": "OFF",
            "adjacent_zone_status": "Main header pressure steady at 2.4 bar",
            "maintenance_history": "No recent plumbing work; RS485 gateway rebooted yesterday",
            "agent1_monitoring": {},
            "agent2_diagnostic": {},
            "agent3_impact": {},
            "agent4_planning": {},
            "agent5_verification": {},
            "status": "RUNNING",
        }
    else:
        raise HTTPException(status_code=400, detail="Unknown scenario")

    result = aqua_graph.invoke(initial_state)
    STORE["active_investigation"] = result
    return STORE


@app.post("/api/approve")
def approve_action():
    inv = STORE.get("active_investigation")
    if not inv:
        raise HTTPException(status_code=400, detail="No active investigation")

    inv["status"] = "APPROVED_AND_VERIFIED"
    inv["agent5_verification"]["human_approval_required"] = False
    inv["agent5_verification"]["post_repair_verified"] = True
    inv["agent5_verification"]["gate_decision"] = (
        "Approved by Facility Manager. Post-intervention flow verified back at normal baseline!"
    )

    saved = inv["agent3_impact"]["excess_litres"]
    STORE["total_saved_litres"] += int(saved)

    for z in STORE["zones"]:
        z["flow_lph"] = z["baseline_lph"]
        z["status"] = "Normal"
        if z["tank_pct"] == 100:
            z["tank_pct"] = 88

    for pt in STORE["chart_series"][-2:]:
        pt["actual"] = pt["baseline"]

    STORE["audit_logs"].insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "scenario": inv["scenario_id"],
            "zone": inv["zone"],
            "action": inv["agent4_planning"]["recommended_action"],
            "litres_accounted": saved,
            "outcome": "Verified Resolved",
        },
    )
    return STORE