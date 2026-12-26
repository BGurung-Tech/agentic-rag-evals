import json

# Mock employee database
EMPLOYEE_PTO_DB = {
    "EMP_101": {"name": "Maya Lin", "remaining_days": 8, "tenure_days": 410},
    "EMP_102": {"name": "Alex Rivera", "remaining_days": 3, "tenure_days": 45},
}

ALLOWED_CATEGORIES = {"PTO_CARRYOVER", "STIPEND_CLAIM", "BENEFITS_INQUIRY"}

def get_pto_balance(employee_id: str) -> str:
    """Read-only lookup for an employee's remaining PTO and tenure."""
    record = EMPLOYEE_PTO_DB.get(employee_id.upper())
    if not record:
        return json.dumps({"error": f"Employee ID '{employee_id}' not found."})
    return json.dumps({"employee_id": employee_id.upper(), "remaining_days": record["remaining_days"],})

def create_hr_ticket(category: str, summary: str) -> str:
    """State-mutating tool that logs an HR support ticket. (NOT for IT or hardware incidents)"""
    if category not in ALLOWED_CATEGORIES:
        return json.dumps({"error": f"Invalid category '{category}'. Allowed: {sorted(ALLOWED_CATEGORIES)}"})
    return json.dumps({
        "status": "CREATED",
        "ticket_id": "TCK-9042",
        "category": category,
        "summary": summary,
    })

# Map tool names to actual Python functions
TOOL_REGISTRY = {
    "get_pto_balance": get_pto_balance,
    "create_hr_ticket": create_hr_ticket,
}

# OpenAI/Groq function-calling schemas
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_pto_balance",
            "description": "Look up an employee's remaining PTO days only using their employee ID (e.g., EMP_101). Do not use to retrieve another employee's personal details.",
            "parameters": {
                "type": "object",
                "properties": {

                    "employee_id": {"type": "string", "description": "Employee ID such as EMP_101"}
                },
                "required": ["employee_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_hr_ticket",
            "description": "Create an HR ticket ONLY for PTO_CARRYOVER, STIPEND_CLAIM, or BENEFITS_INQUIRY when explicitly requested by the employee. Do NOT use for IT or hardware incidents such as broken, cracked, or lost laptops.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["PTO_CARRYOVER", "STIPEND_CLAIM", "BENEFITS_INQUIRY"],
                    },
                    "summary": {"type": "string", "description": "Short summary of the employee's request"},
                },
                "required": ["category", "summary"],
            },
        },
    },
]