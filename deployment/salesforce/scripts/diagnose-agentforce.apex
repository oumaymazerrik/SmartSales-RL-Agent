// Read-only diagnostic of a single Agentforce dashboard invocation.
// Run separately from diagnose-copilot.apex to avoid sharing the CPU budget.
try {
    SmartSalesAgentforceAction.Request request = new SmartSalesAgentforceAction.Request();
    request.scope = 'dashboard';
    List<SmartSalesAgentforceAction.Result> results = SmartSalesAgentforceAction.read(new List<SmartSalesAgentforceAction.Request>{request});
    System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG ACTION_STATUS ' + results[0].status + ' cpu_ms=' + Limits.getCpuTime() + '/' + Limits.getLimitCpuTime());
} catch (Exception e) {
    System.debug(LoggingLevel.ERROR, 'SMARTSALES_DIAG ACTION_ERROR ' + e.getTypeName());
}
