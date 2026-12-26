// Read-only diagnostic. Run diagnose-agentforce.apex in a separate transaction.
// No Lead data, predictions or secrets are logged.
Map<String,Object> overview;
try {
    overview = (Map<String,Object>)JSON.deserializeUntyped(SmartSalesDashboardController.getOverview());
    System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG OVERVIEW_OK total=' + overview.get('total') + ' cpu_ms=' + Limits.getCpuTime());
} catch (Exception e) {
    System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG OVERVIEW_ERROR ' + e.getTypeName() + ' line=' + e.getLineNumber());
    if (e instanceof QueryException) System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG QUERY_ERROR ' + e.getMessage());
}
if (overview != null) {
    try {
        overview.remove('priorities');
        Map<String,String> facts = SmartSalesNativeCopilot.dashboardFacts(overview);
        System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG FACTS_OK count=' + facts.size() + ' cpu_ms=' + Limits.getCpuTime() + '/' + Limits.getLimitCpuTime());
    } catch (Exception e) {
        System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG FACTS_ERROR ' + e.getTypeName() + ' line=' + e.getLineNumber());
        if (e instanceof QueryException) System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG QUERY_ERROR ' + e.getMessage());
    }
}
