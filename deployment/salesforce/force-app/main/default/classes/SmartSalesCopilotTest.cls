@IsTest
private class SmartSalesCopilotTest {
    private class NativeMock extends SmartSalesNativeCopilot.PromptProvider {
        public override String generate(String templateName,String contextJson) {
            Map<String,Object> payload=(Map<String,Object>)JSON.deserializeUntyped(contextJson);
            if (templateName==SmartSalesNativeCopilot.DASHBOARD_TEMPLATE) {
                System.assert(!payload.containsKey('priorities'));
                Map<String,Object> facts=(Map<String,Object>)payload.get('facts');
                System.assert(facts.containsKey('independent'));
                return '{"fact_ids":["independent","benchmark"]}';
            }
            System.assertEquals(SmartSalesNativeCopilot.LEAD_TEMPLATE,templateName);
            System.assert(payload.containsKey('prediction'));
            Map<String,Object> crm=(Map<String,Object>)payload.get('crm');
            System.assert(!crm.containsKey('lead_id'),'Lead identifier must not reach native prompt');
            return JSON.serialize(new Map<String,Object>{'analysis'=>'Contextual facts','content'=>((String)payload.get('mode')=='analyze'?'':'Preparation only'),'limitations'=>'Verify draft'});
        }
    }
    private class InvalidMock extends SmartSalesNativeCopilot.PromptProvider {
        public override String generate(String templateName,String contextJson) { return '{"action":"Call","fact_ids":["invented"]}'; }
    }

    // Insert actual synthetic Leads, with a coherent snapshot exactly like the Python publisher.
    private static Lead makeLead(String suffix,String review,Boolean expired) {
        Lead l=new Lead(LastName='Copilot '+suffix,Company='Example company',Title='Manager',
            SmartSales_Simulation_Id__c='SMARTSALES-COPILOT-'+suffix,SmartSales_Review_Status__c=review,
            Emails_Opened__c=0,Emails_Replied__c=0,Calls_Answered__c=0,Interest_Score__c=50,Available_Budget__c=50,
            Product_Price__c=100,Readiness_Score__c=50,Contacts_Last_7_Days__c=0,Days_Since_Last_Contact__c=0,
            Days_Remaining__c=expired?0:15,Sales_Cycle_Days__c=30);
        Map<String,Object> inputs=new Map<String,Object>();
        for (String key : new List<String>{'Emails_Opened__c','Emails_Replied__c','Calls_Answered__c','Interest_Score__c','Available_Budget__c','Product_Price__c','Readiness_Score__c',
            'Contacts_Last_7_Days__c','Days_Since_Last_Contact__c','Days_Remaining__c','Sales_Cycle_Days__c'}) inputs.put(key,l.get(key));
        l.SmartSales_Recommendation__c=JSON.serialize(new Map<String,Object>{'version'=>'4.0-contextual','simulation_id'=>l.SmartSales_Simulation_Id__c,
            'inputs'=>inputs,'raw_action'=>'Wait','action'=>expired?null:'Wait','flags'=>expired?new List<String>{'expired_cycle'}:new List<String>(),
            'automatic_execution_allowed'=>false,'human_review_required'=>true,
            'state'=>new Map<String,Object>{'engagement'=>0,'interest'=>0.5,'budget'=>0.5,'readiness'=>0.5,'fatigue'=>0,'remaining_time'=>expired?0:0.5},
            'probabilities'=>new Map<String,Object>{'Email'=>0.1,'Call'=>0.1,'Demo'=>0.1,'Wait'=>0.6,'Disqualify'=>0.1}});
        insert l;
        return l;
    }

    private static Map<String,Object> parse(String raw) { return (Map<String,Object>)JSON.deserializeUntyped(raw); }
    private static Map<String,Object> recommendation(Map<String,Object> result) {
        return (Map<String,Object>)((Map<String,Object>)result.get('prediction')).get('recommendation');
    }

    private static void assertRejected(Id key,String mode) {
        Boolean rejected=false;
        try { SmartSalesCopilotController.assist(key,mode,'question'); } catch (AuraHandledException ex) { rejected=true; }
        System.assert(rejected,'Unsafe or stale request should be rejected');
    }

    @IsTest static void nativeLeadEndToEnd() {
        Lead l=makeLead('NATIVE',null,false);
        insert new Task(WhoId=l.Id,Subject='Synthetic interaction',Status='Completed',Priority='Normal',ActivityDate=Date.today());
        SmartSalesNativeCopilot.provider=new NativeMock();
        Test.startTest();
        Map<String,Object> context=SmartSalesCopilotController.readContext(l.Id);
        System.assertEquals('Pending',context.get('review_status'));
        System.assertEquals('Example company',context.get('company'));
        // Task history is optional: WITH USER_MODE may deny the Task query in some orgs.
        // A missing history must not block PPO or the native draft.
        List<String> history=(List<String>)context.get('history');
        System.assertNotEquals(null,history);
        System.assert(history.size()<=1,'Only accessible Task metadata should be returned');
        if (!history.isEmpty()) System.assert(history[0].contains('Completed'));
        Map<String,Object> result=parse(SmartSalesCopilotController.assist(l.Id,'analyze',null));
        System.assertEquals('ok',result.get('status'));
        System.assertEquals('Wait',recommendation(result).get('recommended_action'));
        System.assertEquals(0.6,((Map<String,Object>)recommendation(result).get('action_probabilities')).get('Wait'));
        System.assertEquals(false,recommendation(result).get('automatic_execution_allowed'));
        result=parse(SmartSalesCopilotController.assist(l.Id,'generate','Prepare our next interaction'));
        System.assertEquals('Preparation only',((Map<String,Object>)result.get('draft')).get('content'));
        Test.stopTest();
        Lead unchanged=[SELECT SmartSales_Recommendation__c,SmartSales_Review_Status__c FROM Lead WHERE Id=:l.Id];
        System.assertEquals(l.SmartSales_Recommendation__c,unchanged.SmartSales_Recommendation__c);
        System.assertEquals(null,unchanged.SmartSales_Review_Status__c);
    }

    @IsTest static void staleAndReviewOnlyLeadPaths() {
        Lead expired=makeLead('EXPIRED',null,true);
        Lead refused=makeLead('REFUSED','Refused',false);
        Lead stale=makeLead('STALE',null,false);
        stale.Interest_Score__c=60; update stale;
        SmartSalesNativeCopilot.provider=new NativeMock();
        Test.startTest();
        assertRejected(expired.Id,'generate');
        assertRejected(refused.Id,'chat');
        assertRejected(stale.Id,'analyze');
        Map<String,Object> result=parse(SmartSalesCopilotController.assist(expired.Id,'analyze','Explain the flag'));
        System.assertEquals('review_only',recommendation(result).get('decision_status'));
        System.assertEquals(null,recommendation(result).get('recommended_action'));
        System.assertEquals('ok',result.get('status'));
        Test.stopTest();
    }

    @IsTest static void agentReadsLeadAndDashboard() {
        Lead l=makeLead('AGENT',null,false), blocked=makeLead('AGENTBLOCK',null,true);
        SmartSalesAgentforceAction.Request leadRequest=new SmartSalesAgentforceAction.Request(); leadRequest.scope='lead'; leadRequest.leadId=String.valueOf(l.Id);
        SmartSalesAgentforceAction.Request restricted=new SmartSalesAgentforceAction.Request(); restricted.scope='lead'; restricted.leadId=String.valueOf(blocked.Id);
        SmartSalesAgentforceAction.Request dashboard=new SmartSalesAgentforceAction.Request(); dashboard.scope='dashboard';
        SmartSalesAgentforceAction.Request wrongId=new SmartSalesAgentforceAction.Request(); wrongId.scope='lead'; wrongId.leadId=String.valueOf(UserInfo.getUserId());
        Test.startTest();
        List<SmartSalesAgentforceAction.Result> results=SmartSalesAgentforceAction.read(new List<SmartSalesAgentforceAction.Request>{leadRequest,restricted,dashboard,wrongId,null});
        Test.stopTest();
        System.assertEquals(5,results.size());
        System.assertEquals('ok',results[0].status);
        Map<String,Object> context=parse(results[0].contextJson);
        System.assert(!((Map<String,Object>)context.get('crm')).containsKey('lead_id'));
        System.assertEquals('Wait',recommendation(context).get('recommended_action'));
        System.assertEquals('internal analysis only; no outreach draft',parse(results[1].contextJson).get('allowed_operation'));
        System.assertEquals('ok',results[2].status);
        System.assert(parse(results[2].contextJson).containsKey('benchmark'));
        System.assertEquals('unavailable',results[3].status);
        System.assertEquals('unavailable',results[4].status);
    }

    private class ExternalMock extends SmartSalesCopilotController.ExternalTransport {
        public Integer calls=0;
        public String scenario='valid';
        public override HttpResponse send(HttpRequest request) {
            calls++;
            System.assertEquals('POST',request.getMethod());
            System.assert(request.getEndpoint().startsWith('callout:SmartSales_Copilot/v4/copilot/'));
            HttpResponse response=new HttpResponse(); response.setStatusCode(scenario=='http_error'?503:200);
            String rawAction=scenario=='wrong_action'?'Call':'Wait';
            List<String> flags=scenario=='wrong_flags'?new List<String>{'expired_cycle'}:new List<String>();
            Decimal waitProb=scenario=='wrong_probability'?0.5:0.6;
            Decimal demoProb=scenario=='wrong_probability'?0.2:0.1;
            response.setBody(JSON.serialize(new Map<String,Object>{'status'=>'ok','prediction'=>new Map<String,Object>{'recommendation'=>new Map<String,Object>{
                'model_recommended_action'=>rawAction,'recommended_action'=>rawAction,'review_flags'=>flags,
                'action_probabilities'=>new Map<String,Object>{'Email'=>0.1,'Call'=>0.1,'Demo'=>demoProb,'Wait'=>waitProb,'Disqualify'=>0.1}}},
                'draft'=>new Map<String,Object>{'analysis'=>'External mock','content'=>'','limitations'=>'Synthetic test'}}));
            return response;
        }
    }

    private static User createTestUser(String suffix) {
        User u=new User(Alias='sstest',Email='smartsales-test@example.com',EmailEncodingKey='UTF-8',LastName='SmartSales test',
            LanguageLocaleKey='en_US',LocaleSidKey='en_US',TimeZoneSidKey='America/Los_Angeles',ProfileId=UserInfo.getProfileId(),
            Username='smartsales.'+suffix+'.'+UserInfo.getOrganizationId()+'.'+String.valueOf(DateTime.now().getTime())+'@example.com');
        insert u;
        // The new user does not inherit permission-set assignments from the running admin.
        // Grant the real read-only Copilot permissions before any WITH USER_MODE query.
        PermissionSet copilot=[SELECT Id FROM PermissionSet WHERE Name='SmartSales_Copilot' LIMIT 1];
        insert new PermissionSetAssignment(AssigneeId=u.Id,PermissionSetId=copilot.Id);
        return u;
    }

    @IsTest static void externalFallbackRequiresPermissionAndPreservesPpo() {
        // Real custom permission assignment in isolated test data; no actual external callout.
        User u=createTestUser('optin');
        PermissionSet permission=[SELECT Id FROM PermissionSet WHERE Name='SmartSales_External_Fallback' LIMIT 1];
        insert new PermissionSetAssignment(AssigneeId=u.Id,PermissionSetId=permission.Id);
        System.runAs(u) {
            Lead l=makeLead('EXTERNAL',null,false);
            SmartSalesNativeCopilot.provider=new InvalidMock();
            ExternalMock mock=new ExternalMock(); SmartSalesCopilotController.transport=mock;
            Test.startTest();
            System.assert(FeatureManagement.checkPermission('SmartSales_External_LLM_Fallback'),'Fallback permission assignment must be effective');
            System.assertEquals('Wait',recommendation(SmartSalesCopilotController.readContext(l.Id)).get('recommended_action'));
            Map<String,Object> result=parse(SmartSalesCopilotController.assist(l.Id,'analyze','test'));
            System.assertEquals(1,mock.calls);
            System.assertEquals('external_fallback',result.get('provider'));
            System.assertEquals('Wait',recommendation(result).get('recommended_action'));
            System.assertEquals(false,recommendation(result).get('automatic_execution_allowed'));
            for (String scenario : new List<String>{'http_error','wrong_flags','wrong_probability'}) {
                mock.scenario=scenario;
                Map<String,Object> rejected=parse(SmartSalesCopilotController.assist(l.Id,'analyze','test'));
                System.assertEquals('unavailable',rejected.get('status'));
                System.assertEquals('Wait',recommendation(rejected).get('recommended_action'));
            }
            mock.scenario='wrong_action';
            assertRejected(l.Id,'analyze');
            Test.stopTest();
            System.assertEquals(5,mock.calls);
        }
    }

    @IsTest static void unavailableNativeKeepsFactsWithoutExternalPermission() {
        User u=createTestUser('nooptin');
        System.runAs(u) {
            Lead l=makeLead('NOOPTIN',null,false);
            SmartSalesNativeCopilot.provider=new InvalidMock();
            ExternalMock mock=new ExternalMock(); SmartSalesCopilotController.transport=mock;
            Test.startTest();
            System.assert(!FeatureManagement.checkPermission('SmartSales_External_LLM_Fallback'),'Test user must not have external fallback permission');
            System.assertEquals('Wait',recommendation(SmartSalesCopilotController.readContext(l.Id)).get('recommended_action'));
            Map<String,Object> result=parse(SmartSalesCopilotController.assist(l.Id,'analyze','test'));
            Map<String,Object> dashboard=parse(SmartSalesCopilotController.dashboard(null));
            Test.stopTest();
            System.assertEquals(0,mock.calls,'External transport must not be invoked without opt-in');
            System.assertEquals('unavailable',result.get('status'));
            System.assertEquals('Wait',recommendation(result).get('recommended_action'));
            System.assertEquals('unavailable',dashboard.get('status'));
            System.assert(((List<Object>)dashboard.get('facts')).size()>0);
        }
    }
    @IsTest static void dashboardSendsServerFacts() {
        SmartSalesNativeCopilot.provider=new NativeMock();
        Test.startTest(); String response=SmartSalesCopilotController.dashboard('summary'); Test.stopTest();
        System.assert(response.contains('"status":"ok"'));
        System.assert(response.contains('52.7%'));
    }
    @IsTest static void rejectsUnknownMode() {
        Boolean rejected=false;
        try { SmartSalesCopilotController.assist(null,'send','test'); } catch (AuraHandledException ex) { rejected=true; }
        System.assert(rejected);
    }
    @IsTest static void nativePredictionIsNotGenerated() {
        SmartSalesNativeCopilot.provider=new NativeMock();
        Map<String,Object> recommendation=new Map<String,Object>{'model_recommended_action'=>'Wait','recommended_action'=>'Wait','action_probabilities'=>new Map<String,Decimal>{'Wait'=>0.8}};
        Map<String,Object> prediction=new Map<String,Object>{'recommendation'=>recommendation};
        Map<String,Object> context=new Map<String,Object>{'review_status'=>'Pending','crm'=>new Map<String,Object>()};
        Map<String,Object> response=SmartSalesNativeCopilot.lead(context,prediction,'analyze');
        System.assertEquals(prediction,response.get('prediction'));
        System.assertEquals('salesforce_native',response.get('provider'));
        SmartSalesNativeCopilot.provider=new InvalidMock();
        Boolean rejected=false;
        try { SmartSalesNativeCopilot.lead(context,prediction,'analyze'); } catch (SmartSalesNativeCopilot.GenerationException ex) { rejected=true; }
        System.assert(rejected);
    }
    @IsTest static void rejectsInventedFactAndBlockedDraft() {
        SmartSalesNativeCopilot.provider=new InvalidMock();
        Boolean rejected=false;
        try { SmartSalesNativeCopilot.dashboard(new Map<String,String>{'total'=>'Actual 1'},'summary'); } catch (SmartSalesNativeCopilot.GenerationException ex) { rejected=true; }
        System.assert(rejected);
        rejected=false;
        Map<String,Object> rec=new Map<String,Object>{'model_recommended_action'=>'Call','recommended_action'=>null};
        try { SmartSalesNativeCopilot.lead(new Map<String,Object>{'review_status'=>'Pending'},new Map<String,Object>{'recommendation'=>rec},'generate'); }
        catch (SmartSalesNativeCopilot.GenerationException ex) { rejected=true; }
        System.assert(rejected);
    }
    @IsTest static void stateAndFlagsValidated() {
        Map<String,Object> crm=new Map<String,Object>{'emails_opened'=>0,'emails_replied'=>0,'calls_answered'=>0,
            'interest_score'=>50,'available_budget'=>50,'product_price'=>100,'readiness_score'=>50,
            'contacts_last_7_days'=>0,'days_since_last_contact'=>0,'days_remaining'=>15,'sales_cycle_days'=>30};
        Map<String,Object> snap=new Map<String,Object>{'state'=>new Map<String,Object>{'engagement'=>0,'interest'=>0.5,'budget'=>0.5,'readiness'=>0.5,'fatigue'=>0,'remaining_time'=>0.5},
            'probabilities'=>new Map<String,Object>{'Email'=>0.1,'Call'=>0.1,'Demo'=>0.1,'Wait'=>0.6,'Disqualify'=>0.1},
            'raw_action'=>'Wait','action'=>'Wait','flags'=>new List<Object>()};
        Map<String,Object> result=SmartSalesCopilotController.validateSnapshot(snap,crm);
        System.assert(result.containsKey('recommendation'));
        snap.put('action','Call'); Boolean rejected=false;
        try { SmartSalesCopilotController.validateSnapshot(snap,crm); } catch (AuraHandledException ex) { rejected=true; }
        System.assert(rejected);
    }
    @IsTest static void agentActionRejectsUnsupportedScope() {
        SmartSalesAgentforceAction.Request req=new SmartSalesAgentforceAction.Request(); req.scope='send';
        List<SmartSalesAgentforceAction.Result> results=SmartSalesAgentforceAction.read(new List<SmartSalesAgentforceAction.Request>{req});
        System.assertEquals('unavailable',results[0].status);
    }
}
