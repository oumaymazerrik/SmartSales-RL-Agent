import { LightningElement, api, wire } from 'lwc';
import { getRecord, getFieldValue, updateRecord } from 'lightning/uiRecordApi';
import { ShowToastEvent } from 'lightning/platformShowToastEvent';

const SNAPSHOT = 'SmartSales_Recommendation__c';
const REVIEW = 'SmartSales_Review_Status__c';
const SIMULATION = 'SmartSales_Simulation_Id__c';
const CYCLE = 'SmartSales_Cycle_Result__c';
const INPUTS = ['Emails_Opened__c', 'Emails_Replied__c', 'Calls_Answered__c',
    'Interest_Score__c', 'Available_Budget__c', 'Product_Price__c', 'Readiness_Score__c',
    'Contacts_Last_7_Days__c', 'Days_Since_Last_Contact__c', 'Days_Remaining__c', 'Sales_Cycle_Days__c'];
const FIELDS = [SNAPSHOT, REVIEW, SIMULATION, CYCLE, 'LastModifiedDate', ...INPUTS].map(name => `Lead.${name}`);
const OPTIONAL_FIELDS = ['Lead.Name', 'Lead.Company', 'Lead.Title'];
const ACTIONS = ['Email', 'Call', 'Demo', 'Wait', 'Disqualify'];
const STATES = { engagement: 'Engagement', interest: 'Intérêt', budget: 'Budget',
    readiness: 'Maturité', fatigue: 'Fatigue', remaining_time: 'Temps restant' };
const FLAGS = { expired_cycle: 'Cycle commercial expiré', high_fatigue_contact: 'Fatigue élevée : contact risqué',
    budget_sufficient_disqualification: 'Budget suffisant : disqualification à revoir',
    ready_lead_review: 'Prospect prêt : action à vérifier' };
const LABELS = { Email: 'Email', Call: 'Appel', Demo: 'Démonstration', Wait: 'Attendre', Disqualify: 'Disqualifier' };
const OUTCOME_LABELS = {conversion:'Conversion simulée',churn:'Abandon simulé',timeout:'Cycle expiré',qualified_disqualification:'Disqualification justifiée',unjustified_disqualification:'Disqualification injustifiée',expired_initial:'Déjà expiré'};
const unit = v => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1;

export default class SmartSalesRecommendation extends LightningElement {
    @api recordId;
    @wire(getRecord, { recordId: '$recordId', fields: FIELDS, optionalFields: OPTIONAL_FIELDS }) record;
    saving = false;

    value(field) {
        return this.record?.data ? getFieldValue(this.record.data, `Lead.${field}`) : null;
    }
    get loading() { return !this.record?.data && !this.record?.error; }
    get loadError() { return Boolean(this.record?.error); }
    get snapshot() {
        try {
            const s = JSON.parse(this.value(SNAPSHOT) || 'null');
            if (!s || s.version !== '4.0-contextual' || s.simulation_id !== this.value(SIMULATION)
                || !ACTIONS.includes(s.raw_action) || (s.action !== null && !ACTIONS.includes(s.action))
                || !ACTIONS.every(a => unit(s.probabilities?.[a]))
                || !Object.keys(STATES).every(k => unit(s.state?.[k]))
                || !Array.isArray(s.flags) || !INPUTS.every(f => Number.isFinite(s.inputs?.[f]))
                || s.human_review_required !== true || s.automatic_execution_allowed !== false) return null;
            return s;
        } catch { return null; }
    }
    get hasSnapshot() { return Boolean(this.snapshot); }
    get cycleSnapshot() {
        try {
            const result = JSON.parse(this.value(CYCLE) || 'null');
            if (!result || result.schema !== 1 || result.simulation_only !== true || result.version !== '4.0-contextual'
                || result.simulation_id !== this.value(SIMULATION)
                || !INPUTS.every(field => this.value(field) != null && Number(this.value(field)) === result.input_fields?.[field])
                || !OUTCOME_LABELS[result.ppo?.outcome] || !OUTCOME_LABELS[result.rule?.outcome]
                || result.ppo?.final_state?.length !== 6 || !result.ppo.final_state.every(unit)
                || result.ppo?.actions?.length !== 5 || !result.ppo.actions.every(n=>Number.isInteger(n)&&n>=0&&n<=20)) return null;
            return result;
        } catch { return null; }
    }
    get hasCycle() { return Boolean(this.cycleSnapshot); }
    get ppoOutcome() { return OUTCOME_LABELS[this.cycleSnapshot?.ppo.outcome]; }
    get ruleOutcome() { return OUTCOME_LABELS[this.cycleSnapshot?.rule.outcome]; }
    get simulatedSteps() { return this.cycleSnapshot?.ppo.steps; }
    get simulatedStates() {
        const result=this.cycleSnapshot;
        if (!result) return [];
        return Object.entries(STATES).map(([key,label],i)=>({key,label,value:result.ppo.final_state[i]*100,display:result.ppo.final_state[i].toFixed(2)}));
    }
    get simulatedActions() {
        const result=this.cycleSnapshot;
        if (!result) return [];
        return ACTIONS.map((key,i)=>({key,label:LABELS[key],count:result.ppo.actions[i]}));
    }
    get stale() {
        const s = this.snapshot;
        return !s || INPUTS.some(field => this.value(field) == null || Number(this.value(field)) !== s.inputs[field]);
    }
    get actionLabel() { return LABELS[this.snapshot?.raw_action] || '—'; }
    get version() { return this.snapshot?.version; }
    get rawAction() { return this.snapshot?.raw_action; }
    get showCopilot() { return this.hasSnapshot && !this.stale; }
    get prospectLabel() { return [this.value('Name'), this.value('Company'), this.value('Title')].filter(Boolean).join(' · '); }
    get calculatedAt() { return this.snapshot?.computed_at; }
    get selectedProbability() { return `${(100 * this.snapshot.probabilities[this.snapshot.raw_action]).toFixed(2)} %`; }
    get reviewStatus() { return this.value(REVIEW); }
    get statusLabel() {
        if (this.reviewStatus === 'Approved') return 'Approuvée';
        if (this.reviewStatus === 'Refused') return 'Refusée';
        if (this.stale) return 'Données modifiées';
        if (this.snapshot?.action == null) return 'Examen requis';
        return 'En attente de validation';
    }
    get probabilities() {
        const s = this.snapshot;
        if (!s) return [];
        return ACTIONS.map(a => ({ key: a, label: LABELS[a], value: 100 * s.probabilities[a],
            display: `${(100 * s.probabilities[a]).toFixed(2)} %`, css: a === s.raw_action ? 'metric selected' : 'metric' }));
    }
    get states() {
        const s = this.snapshot;
        if (!s) return [];
        return Object.entries(STATES).map(([key, label]) => ({ key, label, value: s.state[key] * 100,
            display: s.state[key].toFixed(2) }));
    }
    get alerts() { return (this.snapshot?.flags || []).map((key, index) => ({ key: `${index}-${key}`, label: FLAGS[key] || key })); }
    get hasAlerts() { return this.alerts.length > 0; }
    get disableRefusal() { return this.saving || !this.hasSnapshot || this.stale || Boolean(this.reviewStatus); }
    get disableApproval() { return this.disableRefusal || this.snapshot?.action == null || this.hasAlerts; }

    approve() { if (!this.disableApproval) this.saveDecision('Approved'); }
    refuse() { if (!this.disableRefusal) this.saveDecision('Refused'); }
    async saveDecision(decision) {
        this.saving = true;
        try {
            await updateRecord({ fields: { Id: this.recordId, [REVIEW]: decision } },
                { ifUnmodifiedSince: this.value('LastModifiedDate') });
            this.dispatchEvent(new ShowToastEvent({ title: 'Décision enregistrée',
                message: 'Aucune action commerciale n’a été exécutée.', variant: 'success' }));
        } catch {
            this.dispatchEvent(new ShowToastEvent({ title: 'Enregistrement impossible',
                message: 'Vérifiez vos droits et actualisez la fiche avant de réessayer.', variant: 'error' }));
        } finally { this.saving = false; }
    }
}
