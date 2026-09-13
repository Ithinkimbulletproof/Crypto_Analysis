"""
Пакет автономной торговой системы.

Живой контур (импортируется командами live_monitor / make_predictions /
backtest и реально торгует):
    bybit_executor, grid_trading, grid_backtest, grid_tuner, trade_journal,
    performance_monitor, regime_detector, adaptive_sl_tp, adaptive_controller,
    signal_quality_gate, confidence_calibrator, coin_filters, strategy_utils,
    telegram_notifier, strategy_config.

Заготовки Фазы 4-5, выключенные флагами ENABLE_* в strategy_config и пока
НЕ подключённые ни к одной команде (импортируются только своими тестами):
    circuit_breaker, circuit_breaker_inputs, vpin, execution_tca,
    execution_cost, slippage_model, slippage_adapter, exit_policy,
    position_sizing, hrp_allocation, tail_dependence, drawdown_control,
    correlation_regime, chandelier_trailing, intelligent_stops,
    spoof_detector, pump_dump_filter, funding_timer, funding_adjuster,
    horizon_consensus.

Это разделение — единственное, что отличает две группы файлов: код заготовок
рабочий и покрыт тестами, но его врезка в живой цикл запланирована на
Фазу 6.0 (paper trading). Проверять статус конкретного модуля — по флагу
ENABLE_* рядом с его описанием в strategy_config.
"""
