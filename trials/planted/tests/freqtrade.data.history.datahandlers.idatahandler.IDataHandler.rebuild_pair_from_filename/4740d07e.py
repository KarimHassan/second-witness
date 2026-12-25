import pytest

from freqtrade.data.history.datahandlers.idatahandler import IDataHandler


@pytest.mark.parametrize(
    "filename_pair, expected",
    [
        # first "_" -> "/": BTC + "/" + USDT
        ("BTC_USDT", "BTC/USDT"),
        # first "_" -> "/": ETH + "/" + BTC
        ("ETH_BTC", "ETH/BTC"),
        # first "_" -> "/": XRP + "/" + EUR
        ("XRP_EUR", "XRP/EUR"),
        # digits in the base are kept: 1000SHIB + "/" + USDT
        ("1000SHIB_USDT", "1000SHIB/USDT"),
        # long base name: 1000000BABYDOGE + "/" + USDT
        ("1000000BABYDOGE_USDT", "1000000BABYDOGE/USDT"),
    ],
)
def test_single_underscore_becomes_slash(filename_pair, expected):
    assert IDataHandler.rebuild_pair_from_filename(filename_pair) == expected


@pytest.mark.parametrize(
    "filename_pair, expected",
    [
        # first "_" -> "/", second "_" -> ":": BTC/USDT:USDT
        ("BTC_USDT_USDT", "BTC/USDT:USDT"),
        # inverse-settled contract: BTC/USD:BTC
        ("BTC_USD_BTC", "BTC/USD:BTC"),
        # ETH/USDC:USDC
        ("ETH_USDC_USDC", "ETH/USDC:USDC"),
        # digits in the base: 1000PEPE/USDT:USDT
        ("1000PEPE_USDT_USDT", "1000PEPE/USDT:USDT"),
        # long base name: 1000000BABYDOGE/USDT:USDT
        ("1000000BABYDOGE_USDT_USDT", "1000000BABYDOGE/USDT:USDT"),
    ],
)
def test_second_underscore_becomes_colon(filename_pair, expected):
    assert IDataHandler.rebuild_pair_from_filename(filename_pair) == expected


@pytest.mark.parametrize(
    "filename_pair, expected",
    [
        # dated future: the expiry suffix has no "_" and is kept: BTC/USDT:USDT-261225
        ("BTC_USDT_USDT-261225", "BTC/USDT:USDT-261225"),
        # option-style suffix uses only "-" after the settle currency: BTC/USDT:USDT-261225-50000-C
        ("BTC_USDT_USDT-261225-50000-C", "BTC/USDT:USDT-261225-50000-C"),
    ],
)
def test_contract_suffix_is_preserved(filename_pair, expected):
    assert IDataHandler.rebuild_pair_from_filename(filename_pair) == expected
