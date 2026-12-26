public with sharing class SmartSalesCopilotController {
    private static final Set<String> MODES = new Set<String>{'analyze','generate','chat'};
    private static final Set<String> ACTIONS = new Set<String>{'Email','Call','Demo','Wait','Disqualify'};
    private static final Set<String> STATES = new Set<String>{'engagement','interest','budget','readiness','fatigue','remaining_time'};
    private static final Map<String,String> INPUTS = new Map<String,String>{
        'Emails_Opened__c'=>'emails_opened','Emails_Replied__c'=>'emails_replied','Calls_Answered__c'=>'calls_answered',
        'Interest_Score__c'=>'interest_score','Available_Budget__c'=>'available_budget','Product_Price__c'=>'product_price',
        'Readiness_Score__c'=>'readiness_score','Contacts_Last_7_Days__c'=>'contacts_last_7_days',
        'Days_Since_Last_Contact__c'=>'days_since_last_contact','Days_Remaining__c'=>'days_remaining','Sales_Cycle_Days__c'=>'sales_cycle_days'};

    // Dependency seam for deterministic tests. Production still uses the same Named Credential HTTP call.
    public virtual class ExternalTransport {
        public virtual HttpResponse send(HttpRequest request) { return new Http().send(request); }
    }
    @TestVisible private static ExternalTransport transport=new ExternalTransport();

    @AuraEnabled
    public static String assist(Id leadId, String mode, String question) {
        if (!MODES.contains(mode) || leadId==null ||
            (question!=null && question.length()>1000)) throw new AuraHandledException('Invalid Copilot request.');
        try {
            Map<String,Object> context=readContext(leadId);
            Map<String,Object> prediction=(Map<String,Object>)context.remove('prediction');
            Map<String,Object> rec=(Map<String,Object>)prediction.get('recommendation');
            if (mode!='analyze' && (rec.get('recommended_action')==null || (String)context.get('review_status')=='Refused'))
                throw new AuraHandledException('Review-only or refused recommendation.');
            context.put('question',question==null?'':question);
            try {
                Map<String,Object> nativeContext=context.clone();
                Map<String,Object> crm=((Map<String,Object>)context.get('crm')).clone();
                crm.remove('lead_id'); nativeContext.put('crm',crm);
                return JSON.serialize(SmartSalesNativeCopilot.lead(nativeContext,prediction,mode));
            } catch (Exception nativeError) {
                // External provider is opt-in only; do not silently transmit CRM data.
                if (!externalFallbackAllowed()) return unavailable(prediction,mode);
            }
            String response;
            try { response=callApi(mode,context); }
            catch (Exception unavailableExternal) { return unavailable(prediction,mode); }
            Map<String,Object> parsed=(Map<String,Object>)JSON.deserializeUntyped(response);
            Map<String,Object> externalPrediction=(Map<String,Object>)parsed.get('prediction');
            Map<String,Object> externalRec=(Map<String,Object>)externalPrediction.get('recommendation');
            if ((String)externalRec.get('model_recommended_action')!=(String)rec.get('model_recommended_action') ||
                (String)externalRec.get('recommended_action')!=(String)rec.get('recommended_action'))
                throw new AuraHandledException('Published PPO snapshot differs from current model. Refresh it.');
            // Preserve the published snapshot in the UI, even in fallback mode.
            if (JSON.serialize(externalRec.get('review_flags'))!=JSON.serialize(rec.get('review_flags'))) return unavailable(prediction,mode);
            Map<String,Object> externalProbs=(Map<String,Object>)externalRec.get('action_probabilities'), publishedProbs=(Map<String,Object>)rec.get('action_probabilities');
            for (String action : ACTIONS)
                if (Math.abs(num(externalProbs.get(action))-num(publishedProbs.get(action)))>0.00001) return unavailable(prediction,mode);
            parsed.put('prediction',prediction); parsed.put('provider','external_fallback');
            return JSON.serialize(parsed);
        } catch (Exception ex) { throw new AuraHandledException('Copilot unavailable or recommendation stale. Verify access and configuration.'); }
    }

    private static Boolean externalFallbackAllowed() {
        return FeatureManagement.checkPermission('SmartSales_External_LLM_Fallback');
    }

    private static String unavailable(Map<String,Object> prediction,String mode) {
        return JSON.serialize(new Map<String,Object>{'prediction'=>prediction,'mode'=>mode,'status'=>'unavailable',
            'provider'=>'salesforce_native','draft'=>null,'message'=>'Salesforce AI unavailable. Verify Prompt Builder access and activation. PPO recommendation remains available.'});
    }

    // Called server-side only, never accepting a client-supplied PPO decision.
    public static Map<String,Object> readContext(Id leadId) {
            Lead l = [SELECT Id, Company, Title, SmartSales_Simulation_Id__c, SmartSales_Recommendation__c, SmartSales_Review_Status__c,
                Emails_Opened__c, Emails_Replied__c, Calls_Answered__c, Interest_Score__c, Available_Budget__c, Product_Price__c,
                Readiness_Score__c, Contacts_Last_7_Days__c, Days_Since_Last_Contact__c, Days_Remaining__c, Sales_Cycle_Days__c
                FROM Lead WHERE Id=:leadId WITH USER_MODE LIMIT 1];
            Map<String,Object> snap=(Map<String,Object>)JSON.deserializeUntyped(l.SmartSales_Recommendation__c);
            if (snap==null || (String)snap.get('version')!='4.0-contextual' ||
                String.isBlank(l.SmartSales_Simulation_Id__c) || (String)snap.get('simulation_id')!=l.SmartSales_Simulation_Id__c ||
                (Boolean)snap.get('automatic_execution_allowed')!=false || (Boolean)snap.get('human_review_required')!=true)
                throw new AuraHandledException('Refresh PPO recommendation first.');
            Map<String,Object> previous=(Map<String,Object>)snap.get('inputs');
            Map<String,Object> crm=new Map<String,Object>{'lead_id'=>String.valueOf(l.Id)};
            for (String field : INPUTS.keySet()) {
                if (l.get(field)==null || previous.get(field)==null ||
                    Decimal.valueOf(String.valueOf(l.get(field)))!=Decimal.valueOf(String.valueOf(previous.get(field))))
                    throw new AuraHandledException('Refresh stale PPO recommendation first.');
                crm.put(INPUTS.get(field),l.get(field));
            }
            Map<String,Object> prediction=validateSnapshot(snap,crm);
            List<String> history=new List<String>();
            // Optional, minimal task metadata only; never query email addresses or free-text descriptions.
            try {
                for (Task t : [SELECT ActivityDate, Status, Type FROM Task WHERE WhoId=:leadId WITH USER_MODE ORDER BY ActivityDate DESC NULLS LAST LIMIT 10])
                    history.add(String.valueOf(t.ActivityDate)+' | '+t.Status+' | '+t.Type);
            } catch (Exception ignored) { /* No accessible Task history. */ }
            String review=String.isBlank(l.SmartSales_Review_Status__c)?'Pending':l.SmartSales_Review_Status__c;
            if (review!='Pending' && review!='Approved' && review!='Refused') throw new AuraHandledException('Invalid review status.');
            return new Map<String,Object>{'crm'=>crm,'company'=>l.Company==null?'':l.Company,
                'role'=>l.Title==null?'':l.Title,'history'=>history,'review_status'=>review,'prediction'=>prediction};
    }

    private static Decimal num(Object value) { return Decimal.valueOf(String.valueOf(value)); }
    private static Decimal clip(Decimal value) { return Math.max(0,Math.min(1,value)); }

    @TestVisible private static Map<String,Object> validateSnapshot(Map<String,Object> snap,Map<String,Object> crm) {
        Map<String,Object> state=(Map<String,Object>)snap.get('state'), probs=(Map<String,Object>)snap.get('probabilities');
        List<Object> flags=(List<Object>)snap.get('flags');
        String raw=(String)snap.get('raw_action'), allowed=(String)snap.get('action');
        if (state==null || probs==null || flags==null || state.keySet()!=STATES || probs.keySet()!=ACTIONS || !ACTIONS.contains(raw))
            throw new AuraHandledException('Invalid PPO snapshot.');
        Decimal total=0;
        for (String action : ACTIONS) {
            Decimal probability=num(probs.get(action));
            if (probability<0 || probability>1 || probability>num(probs.get(raw))+0.000001) throw new AuraHandledException('Invalid PPO probabilities.');
            total+=probability;
        }
        if (Math.abs(total-1)>0.00001) throw new AuraHandledException('Invalid PPO distribution.');
        Decimal price=num(crm.get('product_price')), cycle=num(crm.get('sales_cycle_days'));
        if (price<=0 || cycle<=0) throw new AuraHandledException('Invalid CRM values.');
        Map<String,Decimal> computed=new Map<String,Decimal>{
            'engagement'=>clip(0.3*clip(num(crm.get('emails_opened'))/5)+0.4*clip(num(crm.get('emails_replied'))/3)+0.3*clip(num(crm.get('calls_answered'))/3)),
            'interest'=>clip(num(crm.get('interest_score'))/100),'budget'=>clip(num(crm.get('available_budget'))/price),
            'readiness'=>clip(num(crm.get('readiness_score'))/100),'fatigue'=>clip(clip(num(crm.get('contacts_last_7_days'))/7)*(1-clip(num(crm.get('days_since_last_contact'))/7))),
            'remaining_time'=>clip(num(crm.get('days_remaining'))/cycle)};
        for (String field : STATES) {
            Decimal value=num(state.get(field));
            if (value<0 || value>1 || Math.abs(computed.get(field)-value)>0.00001) throw new AuraHandledException('PPO state does not match CRM.');
        }
        Boolean affordable=num(crm.get('available_budget'))>=price, expired=num(crm.get('days_remaining'))==0;
        Decimal fatigue=num(state.get('fatigue'));
        Set<String> expected=new Set<String>(), actual=new Set<String>();
        if (expired) expected.add('expired_cycle');
        if (fatigue>=0.7 && (raw=='Email'||raw=='Call'||raw=='Demo')) expected.add('high_fatigue_contact');
        if (affordable && raw=='Disqualify') expected.add('budget_sufficient_disqualification');
        if (affordable && num(state.get('readiness'))>=0.8 && num(state.get('interest'))>=0.7 && fatigue<0.5 &&
            (raw=='Email'||raw=='Wait'||raw=='Disqualify') && !expired) expected.add('ready_lead_review');
        for (Object flag : flags) { if (!(flag instanceof String)) throw new AuraHandledException('Invalid flag.'); actual.add((String)flag); }
        if (actual!=expected || (expected.isEmpty()?allowed!=raw:allowed!=null)) throw new AuraHandledException('PPO guardrail mismatch.');
        return new Map<String,Object>{'normalized_state'=>state,'recommendation'=>new Map<String,Object>{'model_version'=>'4.0-contextual',
            'model_recommended_action'=>raw,'recommended_action'=>allowed,'action_probabilities'=>probs,'review_flags'=>flags,
            'human_review_required'=>true,'automatic_execution_allowed'=>false,'probability_semantics'=>'Policy action probabilities, not conversion probabilities',
            'decision_status'=>expected.isEmpty()?'pending_human_approval':'review_only'}};
    }

    @AuraEnabled
    public static String dashboard(String question) {
        if (question!=null && question.length()>1000) throw new AuraHandledException('Question too long.');
        Map<String,Object> overview=(Map<String,Object>)JSON.deserializeUntyped(SmartSalesDashboardController.getOverview());
        overview.remove('priorities'); // Never send individual Lead identifiers to the LLM.
        Map<String,String> facts=SmartSalesNativeCopilot.dashboardFacts(overview);
        try {
            return JSON.serialize(SmartSalesNativeCopilot.dashboard(facts,question==null?'':question));
        } catch (Exception ex) {
            if (externalFallbackAllowed()) {
                try { return callApi('dashboard-summary',new Map<String,Object>{'overview'=>overview,'question'=>question==null?'':question}); }
                catch (Exception ignored) { /* Preserve computed facts. */ }
            }
            return JSON.serialize(new Map<String,Object>{'status'=>'unavailable','provider'=>'salesforce_native','facts'=>facts.values(),'message'=>'Salesforce AI unavailable; showing calculated facts.'});
        }
    }

    private static String callApi(String path, Map<String,Object> payload) {
        try {
            HttpRequest req=new HttpRequest();
            req.setEndpoint('callout:SmartSales_Copilot/v4/copilot/'+path);
            req.setMethod('POST'); req.setHeader('Content-Type','application/json'); req.setTimeout(35000);
            req.setBody(JSON.serialize(payload));
            HttpResponse res=transport.send(req);
            if (res.getStatusCode()!=200 || res.getBody().length()>50000) throw new AuraHandledException('Copilot unavailable.');
            return res.getBody();
        } catch (Exception ex) { throw new AuraHandledException('Copilot unavailable. Check the HTTPS Named Credential.'); }
    }
}
