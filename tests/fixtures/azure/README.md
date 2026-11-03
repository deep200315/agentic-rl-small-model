# Azure contract fixtures (from Project C's five real calls, 2026-11-03)

All five calls used one conversation: Kaavali task `bank-008-en`, a lost-card request, up to the
customer's verification details, with Kaavali's 5 tools. `ledger.json` lists them in order.

What each file holds, and how faithful it is:

| file | call | verbatim | rebuilt or redacted |
| --- | --- | --- | --- |
| `chat_gpt4o_request.json` | 1 | the whole request body (rebuilt by the same code, which is deterministic; Kaavali's request code is unchanged since) | host `REDACTED`; key values never recorded |
| `chat_gpt4o_response_200.json` | 1 | status, tool name and arguments (the smoke check found them equal to the task's expected call), prompt and completion tokens | ids `REDACTED`; `content: null`, `finish_reason` and `total_tokens` filled in to match the recorded results |
| `chat_sol_400_invalid_request_error.json` | 3 (call 2 got the same status; its body was not kept) | the error message, and `invalid_request_error`, which was printed as the error's code-or-type | `code: null` inferred because a code would have been printed first |
| `chat_sol_400_unsupported_value.json` | 4 | the error message and code `unsupported_value` | `type` assumed `invalid_request_error`; `param` not recorded |
| `responses_sol_request.json` | 5 | the whole request body (rebuilt as above, Kaavali `064e24b`) | host `REDACTED` |
| `responses_sol_response_200.json` | 5 | status, tool name and arguments, the whole `usage` object | ids `REDACTED`; whether an empty reasoning item came back was not recorded, so none is listed |

No key, host or other secret is in these files (the secret scan in `make check` checks them).
