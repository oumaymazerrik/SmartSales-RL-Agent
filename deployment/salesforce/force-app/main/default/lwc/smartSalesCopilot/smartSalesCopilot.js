import { LightningElement, api } from 'lwc';
import assist from '@salesforce/apex/SmartSalesCopilotController.assist';

export default class SmartSalesCopilot extends LightningElement {
    _recordId;
    _expectedAction;
    _blocked;
    _reviewStatus;
    _snapshotVersion;
    @api get recordId() { return this._recordId; }
    set recordId(value) { if (this._recordId !== value) this.clear(); this._recordId = value; }
    @api get expectedAction() { return this._expectedAction; }
    set expectedAction(value) { if (this._expectedAction !== value) this.clear(); this._expectedAction = value; }
    @api get blocked() { return this._blocked; }
    set blocked(value) { if (this._blocked !== value) this.clear(); this._blocked = value; }
    @api get reviewStatus() { return this._reviewStatus; }
    set reviewStatus(value) { if (this._reviewStatus !== value) this.clear(); this._reviewStatus = value; }
    @api get snapshotVersion() { return this._snapshotVersion; }
    set snapshotVersion(value) { if (this._snapshotVersion !== value) this.clear(); this._snapshotVersion = value; }
    busy = false;
    question = '';
    analysis = '';
    draft = '';
    limitations = '';
    message = '';
    provider = '';
    conversation = [];
    clear() { this.analysis = ''; this.draft = ''; this.limitations = ''; this.message = ''; this.provider = ''; this.question = ''; this.conversation = []; }
    get noDraft() { return !this.draft; }
    get disableGenerate() { return this.busy || this.blocked || this.reviewStatus === 'Refused'; }
    get disableChat() { return this.disableGenerate || !this.question.trim(); }
    changeQuestion(event) { this.question = event.target.value; }
    changeDraft(event) { this.draft = event.target.value; }
    analyze() { this.run('analyze'); }
    generate() { this.run('generate'); }
    chat() { this.run('chat'); }
    async run(mode) {
        if (this.busy || (mode !== 'analyze' && this.disableGenerate)) return;
        const lead = this.recordId, expected = this.expectedAction, review = this.reviewStatus, snapshot = this.snapshotVersion;
        const question = mode === 'chat' ? this.question : '';
        this.busy = true;
        this.message = '';
        try {
            const result = JSON.parse(await assist({leadId:lead, mode, question}));
            if (lead !== this.recordId || expected !== this.expectedAction || review !== this.reviewStatus || snapshot !== this.snapshotVersion) return;
            if (result.prediction?.recommendation?.model_recommended_action !== expected) throw Error('stale');
            this.message = result.message;
            this.provider = result.provider === 'salesforce_native' ? 'Salesforce Einstein / Prompt Builder' : result.provider === 'external_fallback' ? 'Fournisseur externe de secours' : '';
            this.analysis = result.draft?.analysis || '';
            this.limitations = result.draft?.limitations || '';
            if (mode === 'generate') this.draft = result.draft?.content || '';
            if (mode === 'chat' && result.draft) {
                this.conversation = [...this.conversation.slice(-9), {id:`${Date.now()}-${this.conversation.length}`,question,
                    answer:[result.draft.analysis, result.draft.content, result.draft.limitations].filter(Boolean).join('\n\n')}];
                this.question = '';
            }
        } catch { this.message = 'Copilot indisponible. Vérifiez Prompt Builder et les autorisations. La recommandation PPO reste disponible.'; }
        finally { this.busy = false; }
    }
    async copyDraft() {
        try { await navigator.clipboard.writeText(this.draft); this.message = 'Brouillon copié.'; }
        catch { this.message = 'Sélectionnez le texte du brouillon et copiez-le manuellement.'; }
    }
}
