"""Fixed inputs and published prices shared by the dashboard and scripts/fill_numbers.py."""

SAMPLES = {
    "Schedule change": "Hi all, the quarterly budget review has moved from Tuesday to Thursday at 2pm in "
                       "conference room 3B. Please bring updated forecasts for your teams and send any slides "
                       "to me by Wednesday noon so I can combine them.",
    "Contract question": "Sara, legal flagged two clauses in the draft supply agreement with Northwind: the "
                         "termination notice period and the price adjustment formula. Can you review both "
                         "before we send it back to them on Friday?",
    "Volunteer request": "We still need four volunteers for Saturday's food drive at the community center. "
                         "Shifts run from 9 to noon and noon to 3. Reply to this email if you can help and "
                         "let me know which shift works for you.",
}

# Fixed batch for the Cost & Latency tab: 10 short e-mails written for this dashboard.
FIXED_BATCH = [
    "Please remember to submit your timesheets by 5pm Friday so payroll can process them on Monday.",
    "The server maintenance window is tonight from 11pm to 1am. Email and the shared drive will be unavailable.",
    "Attached is the revised agenda for Monday's board meeting. Item four has moved to the end.",
    "Can we push our one-on-one to Thursday morning? Something came up with the client visit on Wednesday.",
    "Reminder that the parking lot will be repaved this weekend. Please park on Elm Street until Tuesday.",
    "The vendor confirmed the new printers will be delivered on the 14th. IT will install them that afternoon.",
    "Great work on the launch event last night. Attendance was double what we expected. Notes to follow.",
    "Our health insurance open enrollment period ends on November 30. Benefits sessions are on the intranet.",
    "The draft press release is ready for review. Please send edits by noon tomorrow so we can publish on time.",
    "Team lunch is moving to the Italian place on Main Street next Friday at 12:30. Let me know dietary needs.",
]

# Published list prices, USD per million tokens, checked 2026-12-18 (see the assumptions panel).
PRICE_PRESETS = {
    "Claude Sonnet 5.5 (mid-tier frontier)": (2.00, 10.00),
    "Claude Opus 5.5 (top-tier frontier)": (4.00, 20.00),
    "OpenAI gpt-6.3-astra (flagship)": (8.00, 40.00),
    "Claude Haiku 5.5 (small, fast)": (0.10, 0.50),
    "OpenAI gpt-6-luna (small)": (0.10, 0.50),
}
