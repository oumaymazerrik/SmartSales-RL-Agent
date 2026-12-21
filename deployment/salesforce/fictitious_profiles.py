"""Deterministic, wholly synthetic B2B contact identities (no real contact details)."""
import hashlib
import re
import random

SIMULATION_ID = re.compile(r'SMARTSALES-(?:DIV3|DIV)-(?:LEAD|CASE)-\d{5}')
FIRST_NAMES = ('Amine','Salma','Youssef','Lina','Mehdi','Ines','Nabil','Nora','Karim','Sara',
               'Rania','Anas','Meryem','Hamza','Aya','Sofiane','Imane','Omar','Leila','Rayan',
               'Yasmine','Adil','Nadia','Adam','Kenza','Hicham','Zineb','Samir','Malak','Ilyas',
               'Hana','Sami','Nour','Tariq','Dina','Mounir','Selma','Bilal','Siham','Ismail')
LAST_NAMES = ('El Mansouri','Bennani','Alaoui','Berrada','El Amrani','Benali','Lahlou','El Idrissi',
              'Benkirane','Chraibi','El Fassi','Ait Youssef','Ziani','Belkadi','Amrani','El Khatib',
              'Haddadi','Rami','El Ouardi','Saadi','Mellouki','Boussaid','Tazi','El Hadi','Bennis',
              'Bouchentouf','Naciri','El Ghali','Mernissi','Benomar','El Kadi','Fikri','El Alami',
              'Hassani','El Hamdi','Othmani','Lazrak','Zerouali','El Azzouzi','Bouzid')
CITIES = ('Casablanca','Rabat','Tanger','Marrakech','Agadir','Mohammedia','Kenitra','Fes','Oujda','Tetouan')
TITLES = ('Responsable commercial','Directeur des operations','Responsable informatique',
          'Responsable achats','Directeur administratif et financier','Responsable transformation digitale',
          'Directeur marketing','Chef de projet CRM','Responsable relation client','Directeur general',
          'Responsable business development','Responsable systemes information','Responsable logistique')
COMPANY_PREFIXES = ('Noveria','Alvessa','Teralis','Kenzora','Lumeris','Novalya','Oryvia','Velmora','Nexoria',
                    'Arvenza','Solveta','Kalvion','Meravie','Avelora','Tivoria','Zenvora','Rivanto','Orvessa',
                    'Celyra','Nuvello','Zeravia','Maventa','Norevia','Alveris','Lunovia')
COMPANY_SUFFIXES = ('Solutions','Services','Industries','Digital','Logistique','Distribution','Conseil',
                    'Technologies','Commerce','Systems','Equipements','Groupe','Data','Bureau',' Energie')
PROFILE_FIELDS = ('FirstName','LastName','Company','Title','City','Email','Website')
OPTIONAL_OPTOUT_FIELDS = ('HasOptedOutOfEmail','DoNotCall')


def profile(simulation_id, include_optouts=False):
    if not isinstance(simulation_id, str) or not SIMULATION_ID.fullmatch(simulation_id):
        raise ValueError('Not a recognized SmartSales synthetic identifier')
    seed = int.from_bytes(hashlib.sha256(simulation_id.encode()).digest()[:8], 'big')
    rng = random.Random(seed)
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    prefix, suffix = rng.choice(COMPANY_PREFIXES), rng.choice(COMPANY_SUFFIXES)
    company = f'{prefix} {suffix.strip()}'
    slug = re.sub(r'[^a-z0-9]', '', company.lower())
    tag = simulation_id.removeprefix('SMARTSALES-').lower().replace('-', '')
    email_name = re.sub(r'[^a-z0-9.]', '', f'{first}.{last}'.lower())
    identity = dict(FirstName=first, LastName=last, Company=company, Title=rng.choice(TITLES),
                City=rng.choice(CITIES), Email=f'{email_name}.{tag}@example.invalid',
                Website=f'https://{slug}.example.invalid')
    if include_optouts:
        identity.update({field: True for field in OPTIONAL_OPTOUT_FIELDS})
    return identity
