@IsTest
private class SmartSalesDashboardTest {
    private static Lead sample(String raw, String action, String review, List<String> flags) {
        Lead l = new Lead(LastName='TEST', Company='TEST', SmartSales_Simulation_Id__c='SMARTSALES-TEST',
            SmartSales_Review_Status__c=review, Emails_Opened__c=1, Emails_Replied__c=0, Calls_Answered__c=0,
            Interest_Score__c=50, Available_Budget__c=500, Product_Price__c=100, Readiness_Score__c=50,
            Contacts_Last_7_Days__c=1, Days_Since_Last_Contact__c=2, Days_Remaining__c=10, Sales_Cycle_Days__c=30);
        Map<String,Object> inputs = new Map<String,Object>();
        for(String key : new List<String>{'Emails_Opened__c','Emails_Replied__c','Calls_Answered__c','Interest_Score__c',
            'Available_Budget__c','Product_Price__c','Readiness_Score__c','Contacts_Last_7_Days__c',
            'Days_Since_Last_Contact__c','Days_Remaining__c','Sales_Cycle_Days__c'}) inputs.put(key,l.get(key));
        l.SmartSales_Recommendation__c = JSON.serialize(new Map<String,Object>{'version'=>'4.0-contextual',
            'simulation_id'=>'SMARTSALES-TEST','raw_action'=>raw,'action'=>action,'flags'=>flags,'inputs'=>inputs,
            'automatic_execution_allowed'=>false,'human_review_required'=>true});
        return l;
    }
    @IsTest static void countsAreExclusiveAndAllActionsPresent() {
        SmartSalesDashboardController.Overview s = new SmartSalesDashboardController.Overview();
        SmartSalesDashboardController.addLead(s,sample('Email','Email',null,new List<String>()));
        SmartSalesDashboardController.addLead(s,sample('Call','Call','Approved',new List<String>()));
        SmartSalesDashboardController.addLead(s,sample('Demo','Demo','Refused',new List<String>()));
        SmartSalesDashboardController.addLead(s,sample('Wait',null,null,new List<String>{'expired_cycle','expired_cycle'}));
        Lead stale = sample('Disqualify','Disqualify','Approved',new List<String>()); stale.Days_Remaining__c=9;
        SmartSalesDashboardController.addLead(s,stale);
        SmartSalesDashboardController.addLead(s,new Lead());
        Lead invalid = new Lead(SmartSales_Recommendation__c='invalid json');
        SmartSalesDashboardController.addLead(s,invalid);
        System.assertEquals(7,s.total);
        System.assertEquals(5,s.published);
        System.assertEquals(1,s.pending); System.assertEquals(1,s.approved); System.assertEquals(1,s.refused);
        System.assertEquals(1,s.blocked); System.assertEquals(1,s.stale);
        System.assertEquals(1,s.missing); System.assertEquals(1,s.invalid);
        System.assertEquals(1,s.flags.get('expired_cycle'));
        for(SmartSalesDashboardController.ActionStats a : s.actions) System.assertEquals(1,a.recommended);
    }
    @IsTest static void userModeQueryReturnsSyntheticLeads() {
        Lead l = sample('Email','Email',null,new List<String>());
        insert l;
        Map<String,Object> overview = (Map<String,Object>)JSON.deserializeUntyped(SmartSalesDashboardController.getOverview());
        System.assertEquals('1',String.valueOf(overview.get('total')));
        System.assertEquals('1',String.valueOf(overview.get('published')));
    }
    @IsTest static void priorityRankingHandlesFirstAppendInsertionTiesAndCap() {
        List<Lead> leads = new List<Lead>();
        for (Integer score : new List<Integer>{80,70,90,75,95,100,85,72,98,79,81,99,99}) {
            Lead l = sample('Demo','Demo',null,new List<String>());
            l.SmartSales_Simulation_Id__c = 'SMARTSALES-PRIORITY-' + leads.size();
            l.Interest_Score__c = score;
            l.Readiness_Score__c = score;
            Map<String,Object> snapshot = (Map<String,Object>)JSON.deserializeUntyped(l.SmartSales_Recommendation__c);
            snapshot.put('simulation_id',l.SmartSales_Simulation_Id__c);
            Map<String,Object> inputs = (Map<String,Object>)snapshot.get('inputs');
            inputs.put('Interest_Score__c',score);
            inputs.put('Readiness_Score__c',score);
            l.SmartSales_Recommendation__c = JSON.serialize(snapshot);
            leads.add(l);
        }
        insert leads;
        SmartSalesDashboardController.Overview ranked = new SmartSalesDashboardController.Overview();
        for (Lead l : leads) SmartSalesDashboardController.addLead(ranked,l);
        System.assertEquals(13,ranked.pending);
        System.assertEquals(10,ranked.priorities.size());
        List<Integer> expected = new List<Integer>{200,198,198,196,190,180,170,162,160,158};
        for (Integer i=0;i<expected.size();i++) System.assertEquals(Decimal.valueOf(String.valueOf(expected[i])),ranked.priorities[i].score);
        System.assertEquals(leads[11].Id,ranked.priorities[1].leadId,'Equal scores retain insertion order');
        System.assertEquals(leads[12].Id,ranked.priorities[2].leadId);
        // Exercise the real user-mode dashboard and the Agentforce action as well.
        Map<String,Object> overview = (Map<String,Object>)JSON.deserializeUntyped(SmartSalesDashboardController.getOverview());
        System.assertEquals('13',String.valueOf(overview.get('total')));
        System.assertEquals(10,((List<Object>)overview.get('priorities')).size());
        SmartSalesAgentforceAction.Request req = new SmartSalesAgentforceAction.Request();
        req.scope = 'dashboard';
        List<SmartSalesAgentforceAction.Result> results = SmartSalesAgentforceAction.read(new List<SmartSalesAgentforceAction.Request>{req});
        System.assertEquals('ok',results[0].status);
    }
    @IsTest static void simulatedCyclesAreSeparateAndValidated() {
        Lead l=sample('Demo','Demo',null,new List<String>());
        Map<String,Object> rec=(Map<String,Object>)JSON.deserializeUntyped(l.SmartSales_Recommendation__c);
        Map<String,Object> ppo=new Map<String,Object>{'outcome'=>'conversion','actions'=>new List<Integer>{1,0,1,0,0},'reactions'=>new List<Integer>{2,0,0,0},'steps'=>2};
        Map<String,Object> rule=new Map<String,Object>{'outcome'=>'timeout','actions'=>new List<Integer>{0,0,0,2,0},'reactions'=>new List<Integer>{0,0,0,2},'steps'=>2};
        Map<String,Object> result=new Map<String,Object>{'schema'=>1,'version'=>'4.0-contextual','simulation_only'=>true,
            'simulation_id'=>l.SmartSales_Simulation_Id__c,'input_fields'=>rec.get('inputs'),'ppo'=>ppo,'rule'=>rule};
        l.SmartSales_Cycle_Result__c=JSON.serialize(result);
        SmartSalesDashboardController.Overview stats=new SmartSalesDashboardController.Overview();
        SmartSalesDashboardController.addCycle(stats,l);
        System.assertEquals(1,stats.ppoCycles.total);
        System.assertEquals(1,stats.ppoCycles.converted);
        System.assertEquals(1,stats.ruleCycles.timedOut);
        System.assertEquals(1,stats.ppoCycles.prospects[0]);
        System.assertEquals(1,stats.ppoCycles.counts[2]);
        System.assertEquals(2,stats.ppoCycles.reactions[0]);
        System.assertEquals(2,stats.ruleCycles.counts[3]);
        System.assertEquals(0,stats.approved);
        l.Days_Remaining__c=9;
        SmartSalesDashboardController.addCycle(stats,l);
        System.assertEquals(1,stats.cycleStale);
        l.SmartSales_Cycle_Result__c='not JSON';
        SmartSalesDashboardController.addCycle(stats,l);
        System.assertEquals(1,stats.cycleInvalid);
        System.assertEquals(1,stats.ppoCycles.total);

        // Integer-like strings continue to work; malformed counts must not
        // allow one of the two policies to be accumulated independently.
        l.Days_Remaining__c=10;
        ppo.put('actions',new List<String>{'1','0','1','0','0'});
        l.SmartSales_Cycle_Result__c=JSON.serialize(result);
        SmartSalesDashboardController.addCycle(stats,l);
        System.assertEquals(2,stats.ppoCycles.total);
        System.assertEquals(2,stats.ruleCycles.total);
        rule.put('actions',new List<Integer>{0,0,0,3,0});
        l.SmartSales_Cycle_Result__c=JSON.serialize(result);
        SmartSalesDashboardController.addCycle(stats,l);
        System.assertEquals(2,stats.cycleInvalid);
        System.assertEquals(2,stats.ppoCycles.total);
        System.assertEquals(2,stats.ruleCycles.total);
    }
}
