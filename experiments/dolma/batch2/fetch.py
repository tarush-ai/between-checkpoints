import subprocess, concurrent.futures

names = "anaphor_gender_agreement transitive principle_A_c_command existential_there_object_raising determiner_noun_agreement_1 ellipsis_n_bar_1 wh_questions_subject_gap irregular_past_participle_adjectives adjunct_island matrix_question_npi_licensor_present existential_there_quantifiers_1 irregular_plural_subject_verb_agreement_1".split()


def get(i):
    url = (
        "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/"
        + i
        + ".jsonl"
        if i != "cities"
        else "https://raw.githubusercontent.com/samayo/country-json/master/src/country-by-capital-city.json"
    )
    return subprocess.call(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "30",
            url,
            "-o",
            "inputs/" + i + ".jsonl",
        ]
    )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(5) as p:
        print(list(p.map(get, names + ["cities"])))
