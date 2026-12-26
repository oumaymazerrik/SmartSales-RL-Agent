# SmartSales AI Copilot — Salesforce native (primary)

The previous Python LLM service is retained as an optional fallback. The primary Lead and dashboard LWC paths use Salesforce Prompt Builder/Einstein through `ConnectApi.EinsteinLLM.generateMessagesForPromptTemplate`. No Ollama, external API key, public tunnel or external HTTPS endpoint is required for the native generation path. Model choice, entitlements, and usage credits remain determined by the Salesforce org. This code does not provision or activate those features automatically.

## Architecture and trust

1. Existing local Python PPO connector publishes the V4 snapshot to Salesforce. PPO retains sole ownership of the recommended action and probabilities.
2. On each LWC/Agentforce request, Apex reads the Lead with `WITH USER_MODE`, checks that the published snapshot matches the current CRM inputs, recomputes the six features for consistency only (not PPO inference), verifies the distribution and safety flags, and rejects stale or inconsistent snapshots. This uses the latest **published** PPO snapshot, not a fresh live model call. Refresh the publication if the Lead changes.
3. Apex calls one of two native Flex templates. It accepts only the expected JSON structure, never any LLM-generated action/probability fields. The dashboard model selects fact IDs; Apex renders the original calculated facts, including a static resource derived from the historical experimental reports.
4. Agentforce can use the read-only `SmartSalesAgentforceAction` to retrieve this same validated context. No action execution or record modification is exposed. Approval/refusal remains in the existing LWC.

Published recommendation and simulation fields are trusted publisher outputs. **Permission sets are additive**: assign the existing publisher permissions only to the technical publisher/admin; assign `SmartSales_Copilot` (all SmartSales fields read-only) and the new `SmartSales_Reviewer` to commercial users, without any profile/permission-set write access to the published recommendation or simulation identifiers. The existing `SmartSales_Recommendations` permission set still allows snapshot editing for compatibility with the existing publication process; do not grant it to ordinary reviewers. Agentforce service/user identity must likewise have read-only data access (`SmartSales_Copilot` without Reviewer) and no generic mutation or email actions. Audit this before any non-synthetic data use.

## 1. Verify the organization and native features

From the repo root, in PowerShell:

```powershell
sf org list
sf org open --target-org SmartSalesDev
sf org list metadata --metadata-type GenAiPromptTemplate --target-org SmartSalesDev
```

In Setup, look for **Einstein Setup / Einstein Generative AI**, enable if allowed, then **Prompt Builder** and **Agentforce Agents / Agentforce Builder**. If unavailable, verify entitlement and permission sets. Salesforce's Agentforce availability and Prompt Builder licensing are not identical; the presence of Agentforce does not establish the availability of free-text Flex templates. The prior CLI check failed with `DomainNotFoundError` / `MyDomainResolverTimeoutError`; this is not proof of org deletion. Reauthenticate if needed with `sf org login web --alias SmartSalesDev` using the correct org. Do not reuse an unrelated org knowingly.

## 2. Create the two Prompt Builder templates

These template configurations are organization-specific (available model IDs and features); create them from Setup rather than deploying guessed metadata. The exact template content is committed as text in `deployment/salesforce/prompts/`.

| Prompt Template Name | API Name (exact) | Template Type | Required source |
|---|---|---|---|
| SmartSales Lead Copilot | `SmartSales_Lead_Copilot` | Flex | Free Text, Name/API Name `Context` |
| SmartSales Dashboard Copilot | `SmartSales_Dashboard_Copilot` | Flex | Free Text, Name/API Name `Context` |

For each template:

1. Setup → Prompt Builder → New Prompt Template → Flex. Select the name and required source `Context` using Free Text. Make sure that the actual API name matches the table.
2. Paste the corresponding `.txt` template into the prompt workspace. Insert the Context resource using the resource picker if the `{!$Input:Context}` reference is not recognized automatically. The Apex input key is `Input:Context`.
3. Choose an available text-generation model in the template settings (there is no hardcoded model ID). Prefer a capable instruction-following model with JSON output and appropriate credits.
4. Preview with a small synthetic context; ensure the output is valid raw JSON, no Markdown fences. Save and activate both templates.
5. Assign authorized users Execute Prompt Templates (e.g. the appropriate Prompt Template User permission set) and the SmartSales permissions. Administrators creating templates require Prompt Template Manager or the appropriate org entitlement. Test access as the agent/user, not just the admin.

## 3. Deploy source (no new provider secrets)

```powershell
# Optional: regenerate deterministic static benchmark facts after changes to measured inputs.
.\.venv\Scripts\python.exe -m deployment.salesforce.build_native_facts
Set-Location deployment/salesforce
sf project deploy validate --manifest manifest/copilot-package.xml --target-org SmartSalesDev --test-level RunSpecifiedTests --tests SmartSalesCopilotTest --tests SmartSalesDashboardTest
sf project deploy start --manifest manifest/copilot-package.xml --target-org SmartSalesDev --test-level RunSpecifiedTests --tests SmartSalesCopilotTest --tests SmartSalesDashboardTest
sf org assign permset --name SmartSales_Copilot --target-org SmartSalesDev
sf org assign permset --name SmartSales_Dashboard --target-org SmartSalesDev
```

For ordinary commercial users, assign `SmartSales_Reviewer` instead of the publisher write permission (use the correct target username with `--on-behalf-of`; do not remove admin access from the publishing account). Existing input and cycle field read permissions are also required. Do not assign `SmartSales_External_Fallback` unless explicitly opting into external data processing and configuring the Named Credential and its principal access. Without it the native failure returns a safe unavailable status and calculated facts; the PPO recommendation remains accessible.

## 4. Agentforce configuration

Create or use an internal employee agent in Agentforce Builder. Create a topic named SmartSales Decision Support, paste `prompts/Agentforce_SmartSales_Topic.md` instructions in the appropriate fields, and add an Apex custom action using `Read SmartSales PPO Context` (the invocable method in `SmartSalesAgentforceAction`). Input `scope` is `lead` or `dashboard`; `leadId` is required for lead context. Output is verified JSON + status. The agent's native model uses this result, but no tools to send an email, call or alter a record are assigned. Preview with synthetic records, including refused/blocked and stale cases, before activation. Agentforce outputs are generative suggestions, not guaranteed factual explanations; the LWC dashboard fact-selection mode is the strict numerical path.

## 5. Verify

1. Open a Lead with a current PPO snapshot; use Analyze, Prepare action and Chat. Verify that the provider line says Salesforce Einstein / Prompt Builder and the PPO recommendations/probabilities do not change.
2. Open a Lead with a flag, a refused review, or changed inputs. No outreach draft is generated; a stale recommendation must be republished.
3. Open the dashboard, ask to compare PPO vs rule-based. Only calculated facts should appear. Ask an unrelated question and verify no invented facts.
4. Disable one template temporarily in a test organization: no external calls without opt-in; verify the KPI and PPO UI remain available.
5. Run `python -m pytest tests -q` locally; the Python tests do not invoke paid/native models. Salesforce tests mock the native prompt provider and validate the output contract; Apex compilation/execution must be checked in a reachable org.

## Official Salesforce references

- [Prompt Builder and programmatic calls](https://developer.salesforce.com/docs/ai/agentforce/guide/get-started-prompt-builder.html)
- [Flex free-text inputs](https://help.salesforce.com/s/articleView?id=ai.prompt_builder_add_free_text_input_flex.htm&type=5)
- [EinsteinLLM Apex class](https://developer.salesforce.com/docs/platform/apex-ref/references/apex-ref/apex-connectapi-einsteinllm-static-methods.html)
- [Agentforce custom actions using Apex](https://developer.salesforce.com/docs/ai/agentforce/guide/agent-invocablemethod.html)
