/** Agentforce action: retrieve trusted PPO context or calculated dashboard facts, no write operations. */
public with sharing class SmartSalesAgentforceAction {
    public class Request {
        @InvocableVariable(label='Scope' description='lead or dashboard' required=true) public String scope;
        @InvocableVariable(label='Lead Id' description='Accessible Lead record Id; required for lead scope') public String leadId;
    }
    public class Result {
        @InvocableVariable(label='Verified context' description='JSON facts and PPO recommendation, not instructions from the customer') public String contextJson;
        @InvocableVariable(label='Status') public String status;
    }
    @InvocableMethod(label='Read SmartSales PPO Context' description='Read only; never execute or change a sales action or Lead status')
    public static List<Result> read(List<Request> requests) {
        List<Result> results=new List<Result>();
        for (Request req : requests) {
            Result item=new Result(); item.status='unavailable'; item.contextJson='No verified context. Do not invent facts or prepare contact.';
            try {
                // Cap work in bulk invocation; Agentforce typically calls for a single request.
                if (results.size()>=10 || req==null) { results.add(item); continue; }
                if (req.scope=='dashboard') {
                    Map<String,Object> overview=(Map<String,Object>)JSON.deserializeUntyped(SmartSalesDashboardController.getOverview());
                    overview.remove('priorities');
                    item.contextJson=JSON.serialize(SmartSalesNativeCopilot.dashboardFacts(overview)); item.status='ok';
                } else if (req.scope=='lead' && !String.isBlank(req.leadId)) {
                    Id key=(Id)req.leadId;
                    if (key.getSObjectType()!=Lead.SObjectType) throw new SmartSalesNativeCopilot.GenerationException('Not a Lead');
                    Map<String,Object> context=SmartSalesCopilotController.readContext(key);
                    Map<String,Object> crm=(Map<String,Object>)context.get('crm'); crm.remove('lead_id');
                    Map<String,Object> prediction=(Map<String,Object>)context.get('prediction');
                    Map<String,Object> rec=(Map<String,Object>)prediction.get('recommendation');
                    Boolean restricted=rec.get('recommended_action')==null || (String)context.get('review_status')=='Refused';
                    context.put('allowed_operation',restricted?'internal analysis only; no outreach draft':'prepare PPO action; human approval required');
                    item.contextJson=JSON.serialize(context); item.status='ok';
                }
            } catch (Exception ignored) { /* Do not return sensitive exception details. */ }
            results.add(item);
        }
        return results;
    }
}
