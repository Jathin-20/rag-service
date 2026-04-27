# HANDOFF: Clarifying Questions & Streaming API

**Target Component**: Frontend Chat Interface (Esther)
**Backend PR**: [Clarifying Questions Implementation]
**Date**: 2026-04-02

## 📝 Change Overview
The backend is implementing **Clarifying Questions** to handle ambiguous queries (e.g., missing plan name). Instead of a full answer, the backend may now return a "Clarification Request" which includes a question and multiple-choice options.

Additionally, the `/ask` endpoint will now support **Streaming Responses** via Server-Sent Events (SSE) or chunked transfer.

## 🛠️ API Contract Changes

### QueryResponse (New Fields)
```json
{
  "clarification_needed": true,
  "clarification_question": "Which plan are you asking about?",
  "clarification_options": ["MedCost", "Delta Dental", "CEC Vision"],
  "is_streaming": false
}
```

## 🎨 Frontend Requirements

### 1. Clarification Rendering
- **Condition**: If `clarification_needed` is `true`.
- **UI**: 
  - Display the `clarification_question` text.
  - Render `clarification_options` as **Clickable Chips**.
  - **Action**: When a chip is clicked, trigger a new `/ask` request.
  - **Query Content**: Send the clicked option as the query (either standalone or appended to the original query).

### 2. Streaming Support
- **Endpoint**: `POST /ask`
- **Request**: Add `stream: true` to the `QueryRequest` payload.
- **Handling**:
  - The response will be a stream of characters (SSE or raw chunks).
  - Use a reader (e.g., `Fetch API` with `ReadableStream`) to update the chat message in real-time.
  - **Note**: If `clarification_needed` is triggered, the response will be a **single non-streaming JSON block** instead of a stream.

## 🧪 Testing Handoff
1. Send an ambiguous query like **"What is the coinsurance?"**.
2. Expect `clarification_needed: true` with options.
3. Verify chips appear and trigger a re-query.
4. Send a specific query with `stream: true` and verify typing-style animation.

---
**Status**: IN_PLANNING
**Expected Deployment**: Next Sprint (2.5 days)
