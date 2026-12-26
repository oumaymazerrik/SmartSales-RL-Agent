public with sharing class SmartSalesDashboardController {
    private static final Integer MAX_LEADS = 2000;
    private static final List<String> PPO_ACTION_NAMES = new List<String>{'Email','Call','Demo','Wait','Disqualify'};
    private static final List<String> CRM_INPUT_FIELD_NAMES = new List<String>{'Emails_Opened__c','Emails_Replied__c','Calls_Answered__c',
        'Interest_Score__c','Available_Budget__c','Product_Price__c','Readiness_Score__c','Contacts_Last_7_Days__c',
        'Days_Since_Last_Contact__c','Days_Remaining__c','Sales_Cycle_Days__c'};
    private static final Set<String> CYCLE_OUTCOMES = new Set<String>{'conversion','churn','timeout','qualified_disqualification','unjustified_disqualification','expired_initial'};

    public class CycleStats {
        public Integer total=0, active=0, converted=0, churned=0, timedOut=0, qualified=0, unjustified=0, expired=0;
        public List<Integer> counts = new List<Integer>{0,0,0,0,0};
        public List<Integer> prospects = new List<Integer>{0,0,0,0,0};
        public List<Integer> reactions = new List<Integer>{0,0,0,0};
    }

    public class ActionStats {
        public String action;
        public Integer recommended = 0, pending = 0, approved = 0, refused = 0, blocked = 0, stale = 0;
        public ActionStats(String name) { action = name; }
    }
    public class Overview {
        public Integer highFatigue = 0;
        public List<PriorityLead> priorities = new List<PriorityLead>();
        public Integer total = 0, published = 0, missing = 0, invalid = 0, pending = 0, approved = 0,
            refused = 0, blocked = 0, stale = 0;
        public Boolean truncated = false;
        public List<ActionStats> actions = new List<ActionStats>();
        public Map<String,Integer> flags = new Map<String,Integer>();
        public Integer cycleMissing=0, cycleInvalid=0, cycleStale=0;
        public CycleStats ppoCycles = new CycleStats(), ruleCycles = new CycleStats();
        public Overview() { for(String name : SmartSalesDashboardController.PPO_ACTION_NAMES) actions.add(new ActionStats(name)); }
    }

    public class PriorityLead {
        public Id leadId;
        public String label;
        public String action;
        public Decimal score;
        public PriorityLead(Id key, String name, String raw, Decimal rankScore) { leadId=key; label=name; action=raw; score=rankScore; }
    }

    @AuraEnabled(cacheable=true)
    public static String getOverview() {
        Overview result = new Overview();
        // Query in user mode, respecting Lead sharing and field permissions.
        // SOQL for-loop avoids retaining every long-text snapshot in Apex heap.
        for (Lead lead : [SELECT Id, Name, SmartSales_Simulation_Id__c, SmartSales_Recommendation__c, SmartSales_Cycle_Result__c,
            SmartSales_Review_Status__c, Emails_Opened__c, Emails_Replied__c, Calls_Answered__c,
            Interest_Score__c, Available_Budget__c, Product_Price__c, Readiness_Score__c,
            Contacts_Last_7_Days__c, Days_Since_Last_Contact__c, Days_Remaining__c, Sales_Cycle_Days__c
            FROM Lead WHERE SmartSales_Simulation_Id__c LIKE 'SMARTSALES-%'
            WITH USER_MODE ORDER BY Id LIMIT 2001]) {
            if (result.total == MAX_LEADS) { result.truncated = true; break; }
            addLead(result, lead);
            addCycle(result, lead);
        }
        return JSON.serialize(result);
    }

    // Numeric CRM fields and JSON integers are already numeric; avoid thousands
    // of number -> string -> number conversions for each dashboard transaction.
    private static Decimal asDecimal(Object value) {
        if (value instanceof Decimal) return (Decimal)value;
        if (value instanceof Integer) return (Integer)value;
        return Decimal.valueOf(String.valueOf(value));
    }

    private static Integer asInteger(Object value) {
        return value instanceof Integer ? (Integer)value : Integer.valueOf(String.valueOf(value));
    }

    private static List<Integer> cycleCounts(Object input, Integer expectedSize) {
        List<Object> rawCounts = (List<Object>)input;
        if (rawCounts == null || rawCounts.size()!=expectedSize) return null;
        List<Integer> parsed = new List<Integer>();
        for (Object rawCount : rawCounts) {
            Integer n = asInteger(rawCount);
            if (n<0 || n>20) return null;
            parsed.add(n);
        }
        return parsed;
    }
    private class ValidatedCycle {
        public String outcome;
        public List<Integer> actions, reactions;
        public ValidatedCycle(String outcome, List<Integer> actions, List<Integer> reactions) {
            this.outcome=outcome; this.actions=actions; this.reactions=reactions;
        }
    }
    private static ValidatedCycle validateCycle(Map<String,Object> episode) {
        if (episode==null || !CYCLE_OUTCOMES.contains((String)episode.get('outcome'))) return null;
        List<Integer> actionCounts = cycleCounts(episode.get('actions'),5);
        List<Integer> reactionCounts = cycleCounts(episode.get('reactions'),4);
        if (actionCounts==null || reactionCounts==null) return null;
        Integer steps = asInteger(episode.get('steps')), aSum=0, rSum=0;
        for (Integer n : actionCounts) aSum+=n;
        for (Integer n : reactionCounts) rSum+=n;
        Boolean expired = (String)episode.get('outcome')=='expired_initial';
        if (!(steps>=0 && steps<=20 && aSum==steps && rSum==steps && (expired ? steps==0 : steps>0))) return null;
        return new ValidatedCycle((String)episode.get('outcome'),actionCounts,reactionCounts);
    }
    private static void accumulateCycle(CycleStats totals, ValidatedCycle episode) {
        totals.total++;
        String outcome = episode.outcome;
        if (outcome=='expired_initial') totals.expired++;
        else {
            totals.active++;
            if (outcome=='conversion') totals.converted++;
            else if (outcome=='churn') totals.churned++;
            else if (outcome=='timeout') totals.timedOut++;
            else if (outcome=='qualified_disqualification') totals.qualified++;
            else if (outcome=='unjustified_disqualification') totals.unjustified++;
        }
        // Reuse the validated arrays instead of parsing both arrays again.
        List<Integer> actionCounts=episode.actions, reactionCounts=episode.reactions;
        for (Integer i=0;i<5;i++) { totals.counts[i]+=actionCounts[i]; if(actionCounts[i]>0) totals.prospects[i]++; }
        for (Integer i=0;i<4;i++) totals.reactions[i]+=reactionCounts[i];
    }
    @TestVisible private static void addCycle(Overview result, Lead lead) {
        if (String.isBlank(lead.SmartSales_Cycle_Result__c)) { result.cycleMissing++; return; }
        try {
            Map<String,Object> cycle = (Map<String,Object>)JSON.deserializeUntyped(lead.SmartSales_Cycle_Result__c);
            if ((String)cycle.get('simulation_id')!=lead.SmartSales_Simulation_Id__c ||
                (String)cycle.get('version')!='4.0-contextual' || (Boolean)cycle.get('simulation_only')!=true ||
                String.valueOf(cycle.get('schema'))!='1') { result.cycleInvalid++; return; }
            Map<String,Object> inputMap = (Map<String,Object>)cycle.get('input_fields');
            for (String field : CRM_INPUT_FIELD_NAMES) {
                if (inputMap==null || inputMap.get(field)==null) { result.cycleInvalid++; return; }
                Object currentValue=lead.get(field);
                if (currentValue==null || asDecimal(currentValue)!=asDecimal(inputMap.get(field))) {
                    result.cycleStale++; return;
                }
            }
            ValidatedCycle ppoEpisode=validateCycle((Map<String,Object>)cycle.get('ppo'));
            ValidatedCycle ruleEpisode=validateCycle((Map<String,Object>)cycle.get('rule'));
            if (ppoEpisode==null || ruleEpisode==null ||
                ((ppoEpisode.outcome=='expired_initial') != (ruleEpisode.outcome=='expired_initial'))) { result.cycleInvalid++; return; }
            accumulateCycle(result.ppoCycles,ppoEpisode); accumulateCycle(result.ruleCycles,ruleEpisode);
        } catch (Exception ex) { result.cycleInvalid++; }
    }

    @TestVisible private static void addLead(Overview result, Lead lead) {
        result.total++;
        Decimal fatigue = null;
        if (lead.Contacts_Last_7_Days__c != null && lead.Days_Since_Last_Contact__c != null) {
            fatigue = Math.min(1, Math.max(0, lead.Contacts_Last_7_Days__c / 7)) *
                (1 - Math.min(1, Math.max(0, lead.Days_Since_Last_Contact__c / 7)));
            if (fatigue >= 0.7) result.highFatigue++;
        }
        if (String.isBlank(lead.SmartSales_Recommendation__c)) { result.missing++; return; }
        Map<String,Object> snapshot;
        Map<String,Object> inputs;
        String raw;
        String action;
        List<Object> flags;
        Boolean stale = false;
        try {
            snapshot = (Map<String,Object>)JSON.deserializeUntyped(lead.SmartSales_Recommendation__c);
            raw = (String)snapshot.get('raw_action');
            action = (String)snapshot.get('action');
            flags = (List<Object>)snapshot.get('flags');
            inputs = (Map<String,Object>)snapshot.get('inputs');
            if ((String)snapshot.get('version') != '4.0-contextual'
                || (String)snapshot.get('simulation_id') != lead.SmartSales_Simulation_Id__c
                || !PPO_ACTION_NAMES.contains(raw) || (action != null && action != raw)
                || (Boolean)snapshot.get('automatic_execution_allowed') != false
                || (Boolean)snapshot.get('human_review_required') != true || flags == null || inputs == null) {
                result.invalid++; return;
            }
            for(String field : CRM_INPUT_FIELD_NAMES) {
                if (!inputs.containsKey(field) || inputs.get(field) == null) { result.invalid++; return; }
                Object currentValue = lead.get(field);
                Decimal expected = asDecimal(inputs.get(field));
                if (currentValue == null || asDecimal(currentValue) != expected) stale = true;
            }
            // Validate flags before changing any counters.
            for(Object flag : flags) { if (!(flag instanceof String)) { result.invalid++; return; } }
        } catch (Exception ex) { result.invalid++; return; }

        ActionStats row = null;
        for(ActionStats candidate : result.actions) { if (candidate.action == raw) { row = candidate; break; } }
        result.published++;
        row.recommended++;
        Set<String> distinctFlags = new Set<String>();
        for(Object value : flags) distinctFlags.add((String)value);
        for(String flag : distinctFlags) result.flags.put(flag, result.flags.containsKey(flag) ? result.flags.get(flag)+1 : 1);
        // The categories below are mutually exclusive. Historical decisions on
        // stale snapshots are not counted as current, actionable approvals.
        if (stale) { result.stale++; row.stale++; }
        else if (lead.SmartSales_Review_Status__c == 'Refused') { result.refused++; row.refused++; }
        else if (action == null || !flags.isEmpty()) { result.blocked++; row.blocked++; }
        else if (lead.SmartSales_Review_Status__c == 'Approved') { result.approved++; row.approved++; }
        else {
            result.pending++; row.pending++;
            if (lead.Id != null && (action=='Demo' || action=='Call') && fatigue!=null && fatigue<0.7 &&
                lead.Interest_Score__c>=70 && lead.Readiness_Score__c>=70 && lead.Product_Price__c>0 &&
                lead.Available_Budget__c>=lead.Product_Price__c && lead.Days_Remaining__c>0) {
                PriorityLead candidate = new PriorityLead(lead.Id,lead.Name,action,lead.Interest_Score__c+lead.Readiness_Score__c);
                Integer pos=0;
                while (pos<result.priorities.size() && result.priorities[pos].score>=candidate.score) pos++;
                // Append explicitly when the insertion point is at the end (including an empty list).
                if (pos == result.priorities.size()) result.priorities.add(candidate);
                else result.priorities.add(pos,candidate);
                if (result.priorities.size()>10) result.priorities.remove(10);
            }
        }
    }
}
