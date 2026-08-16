# -*- coding: utf-8 -*-
import unittest

from blackbox_rewrite_core import (
    SYSTEM_PROMPT,
    rewrite_once,
    validate_invariants,
)


class BlackBoxRewriteCoreTests(unittest.TestCase):
    def test_minimal_fragment_passes_through_without_generation(self):
        calls = []
        def fake(system, user):
            calls.append((system, user))
            return "Другой факт."
        self.assertEqual(rewrite_once("Один факт.", fake), "Один факт.")
        self.assertEqual(calls, [])

    def test_exactly_one_generation_call(self):
        calls = []
        src = "Система хранит документы. Сотрудники используют систему ежедневно."
        out = "Документы хранятся в системе, которой сотрудники пользуются каждый день."
        def fake(system, user):
            calls.append((system, user))
            return out
        self.assertEqual(rewrite_once(src, fake), out)
        self.assertEqual(len(calls), 1)

    def test_digit_and_number_word_are_equivalent(self):
        src = "После изменения время сократилось с 18 до 11 минут. Работают 3 администратора."
        dst = "Три администратора поддерживают работу: теперь требуется 11 минут вместо прежних 18."
        self.assertTrue(validate_invariants(src, dst).ok)

    def test_numeric_punctuation_variation_is_allowed(self):
        src = "Прием идет с 09:00 до 18:00, а показатель равен 17,6 %."
        dst = "Показатель равен 17.6 %, прием ведется в интервале 09,00–18,00."
        self.assertTrue(validate_invariants(src, dst).ok)

    def test_missing_or_new_number_falls_back_without_retry(self):
        calls = []
        src = "Проект занял 18 дней и стоил 480000 рублей."
        bad = "Проект занял 11 дней и стоил 480000 рублей."
        def fake(system, user):
            calls.append(1)
            return bad
        self.assertEqual(rewrite_once(src, fake), src)
        self.assertEqual(len(calls), 1)

    def test_quoted_term_and_reference_are_locked(self):
        src = 'Документ R-17/4 вводит термин «контрольная точка»; см. [7].'
        bad = 'В документе R-17/4 используется термин «точка контроля»; см. [7].'
        report = validate_invariants(src, bad)
        self.assertFalse(report.ok)
        self.assertIn('«контрольная точка»', report.missing_quoted_terms)

    def test_prompt_encodes_structural_not_synonymic_rewrite(self):
        low = SYSTEM_PROMPT.lower()
        self.assertIn('один заметно другой каркас', low)
        self.assertIn('не делай пословную замену', low)
        self.assertIn('независимые факты можно', low)
        self.assertIn('верни только готовый', low)


if __name__ == '__main__':
    unittest.main()
