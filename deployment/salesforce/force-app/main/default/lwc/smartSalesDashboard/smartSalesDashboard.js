import { LightningElement, wire } from 'lwc';
import { refreshApex } from '@salesforce/apex';
import getOverview from '@salesforce/apex/SmartSalesDashboardController.getOverview';
import dashboardCopilot from '@salesforce/apex/SmartSalesCopilotController.dashboard';
import { BENCHMARK } from './benchmarkData';

const LABELS = { Email: 'Email', Call: 'Appel', Demo: 'Démo', Wait: 'Attendre', Disqualify: 'Disqualifier' };
const FLAG_LABELS = { expired_cycle: 'Cycle expiré', ready_lead_review: 'Prospect prêt à examiner',
    high_fatigue_contact: 'Fatigue élevée', budget_sufficient_disqualification: 'Budget suffisant' };
const pct = (value, total) => total ? 100 * value / total : 0;
const fmt = new Intl.NumberFormat('fr-FR');

export default class SmartSalesDashboard extends LightningElement {
    data;
    error;
    loading = true;
    lastRefresh;
    wireResult;
    copilotQuestion = '';
    copilotBusy = false;
    copilotFacts = [];
    copilotMessage = '';
    get priorities() { return (this.data?.priorities || []).map(p => ({...p,url:`/lightning/r/Lead/${p.leadId}/view`})); }
    get highFatigue() { return this.data?.highFatigue || 0; }
    setCopilotQuestion(event) { this.copilotQuestion = event.target.value; }
    async askCopilot() {
        if (this.copilotBusy) return;
        this.copilotBusy = true; this.copilotFacts = []; this.copilotMessage = '';
        try {
            const result = JSON.parse(await dashboardCopilot({question:this.copilotQuestion}));
            this.copilotFacts = result.facts.map((fact,i)=>({id:i,fact}));
            this.copilotMessage = result.message;
        } catch { this.copilotMessage = 'Copilot indisponible. Les KPI calculés restent accessibles.'; }
        finally { this.copilotBusy = false; }
    }

    @wire(getOverview) handleOverview(result) {
        this.wireResult = result;
        if (result.data) {
            try {
                this.data = JSON.parse(result.data);
                this.error = null;
                this.lastRefresh = new Date().toISOString();
            } catch { this.data = null; this.error = 'Réponse du tableau de bord invalide.'; }
            this.loading = false;
        } else if (result.error) {
            this.data = null;
            this.error = 'Lecture impossible. Vérifiez les autorisations SmartSales et actualisez.';
            this.loading = false;
        }
    }
    get hasData() { return Boolean(this.data); }
    get coverage() { return `${pct(this.data?.published || 0, this.data?.total || 0).toFixed(1)} %`; }
    get truncated() { return this.data?.truncated; }
    get kpis() {
        const d = this.data;
        if (!d) return [];
        return [
            {key:'total', label:'Prospects simulés', value:fmt.format(d.total), cls:'kpi'},
            {key:'published', label:'Recommandations disponibles', value:fmt.format(d.published), cls:'kpi'},
            {key:'pending', label:'En attente de validation', value:fmt.format(d.pending), cls:'kpi'},
            {key:'approved', label:'Approuvées', value:fmt.format(d.approved), cls:'kpi positive'},
            {key:'refused', label:'Refusées', value:fmt.format(d.refused), cls:'kpi'},
            {key:'blocked', label:'À examiner', value:fmt.format(d.blocked), cls:'kpi caution'},
            {key:'missing', label:'Non publiées', value:fmt.format(d.missing), cls:'kpi'},
            {key:'stale', label:'Obsolètes / invalides', value:fmt.format(d.stale + d.invalid), cls:'kpi caution'}
        ];
    }
    get rows() {
        if (!this.data) return [];
        return this.data.actions.map(row => ({...row, label:LABELS[row.action] || row.action,
            pct: pct(row.recommended, this.data.published), pctText:`${pct(row.recommended, this.data.published).toFixed(1)} %`}));
    }
    get flags() { return Object.entries(this.data?.flags || {}).map(([key,count]) => ({key,label:FLAG_LABELS[key] || key,count})); }
    get hasFlags() { return this.flags.length > 0; }
    get hasCycles() { return Boolean(this.data?.ppoCycles?.total); }
    get cycleCoverage() {
        return this.data ? `${fmt.format(this.data.ppoCycles?.total || 0)} / ${fmt.format(this.data.total)}` : '—';
    }
    get cycleKpis() {
        if (!this.hasCycles) return [];
        const p = this.data.ppoCycles, r = this.data.ruleCycles;
        return [
            {key:'ppo',label:'Conversion PPO (tous)',value:`${pct(p.converted,p.total).toFixed(2)} %`,cls:'kpi positive'},
            {key:'rule',label:'Conversion Rule-Based (tous)',value:`${pct(r.converted,r.total).toFixed(2)} %`,cls:'kpi'},
            {key:'won',label:'Conversions PPO simulées',value:fmt.format(p.converted),cls:'kpi'},
            {key:'gain',label:'Écart PPO - Rule-Based',value:`${(pct(p.converted,p.total)-pct(r.converted,r.total)).toFixed(2)} pts`,cls:'kpi'},
            {key:'activePpo',label:'PPO (cycles actifs)',value:p.active ? `${pct(p.converted,p.active).toFixed(2)} %` : '—',cls:'kpi'},
            {key:'activeRule',label:'Rule-Based (cycles actifs)',value:r.active ? `${pct(r.converted,r.active).toFixed(2)} %` : '—',cls:'kpi'},
            {key:'expired',label:'Cycles déjà expirés',value:fmt.format(p.expired),cls:'kpi'},
            {key:'missing',label:'Résultats manquants / invalides / obsolètes',value:fmt.format(this.data.cycleMissing+this.data.cycleInvalid+this.data.cycleStale),cls:'kpi caution'}
        ];
    }
    get cycleActions() {
        if (!this.hasCycles) return [];
        const p=this.data.ppoCycles,r=this.data.ruleCycles;
        return Object.entries(LABELS).map(([key,label],i)=>({key,label,ppo:p.counts[i],rule:r.counts[i],prospects:p.prospects[i],ruleProspects:r.prospects[i]}));
    }
    get cycleOutcomes() {
        if (!this.hasCycles) return [];
        const p=this.data.ppoCycles,r=this.data.ruleCycles;
        const names={converted:'Convertis',churned:'Abandons',timedOut:'Expirés après simulation',qualified:'Disqualifications justifiées',unjustified:'Disqualifications injustifiées',expired:'Déjà expirés'};
        return Object.entries(names).map(([key,label])=>({key,label,ppo:p[key],rule:r[key]}));
    }
    get cycleReactions() {
        if (!this.hasCycles) return [];
        return ['Positive','Neutre','Négative','Sans contact'].map((label,i)=>({key:label,label,ppo:this.data.ppoCycles.reactions[i],rule:this.data.ruleCycles.reactions[i]}));
    }
    get hasBenchmark() { return Boolean(BENCHMARK?.comparison?.length); }
    get benchmarkProspects() { return BENCHMARK?.prospects; }
    get benchmarkSource() { return BENCHMARK?.source === 'Salesforce synthetic Leads' ? 'Leads Salesforce simulés' : 'Profils locaux de la démonstration Salesforce'; }
    get benchmarkSteps() { return BENCHMARK ? fmt.format(BENCHMARK.steps_per_agent_seed) : ''; }
    get benchmarkRows() {
        return (BENCHMARK?.comparison || []).map(r=>{
            const deployed = r.algorithm==='PPO';
            const rate = deployed ? BENCHMARK.deployed_ppo_reference.metrics.conversion_rate_all : r.conversion_mean;
            return {algorithm:r.algorithm,label:deployed?'PPO déployé':r.algorithm,
                rate,conversionText:`${rate.toFixed(2)} %`};
        });
    }
    get benchmarkPpoSteps() { return BENCHMARK ? fmt.format(BENCHMARK.deployed_ppo_reference.steps) : ''; }
    get benchmarkControlledPpo() { return `${(BENCHMARK?.comparison?.find(r=>r.algorithm==='PPO')?.conversion_mean || 0).toFixed(2)} %`; }
    async reload() {
        if (!this.wireResult || this.loading) return;
        this.loading = true;
        try { await refreshApex(this.wireResult); }
        catch { this.error = 'Actualisation impossible. Réessayez.'; }
        finally { this.loading = false; }
    }
}
