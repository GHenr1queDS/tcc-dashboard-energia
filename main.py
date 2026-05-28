import requests

def procurar_id_dataset(termo_busca):
    # Rota de pesquisa da API do ONS
    url = f"https://dados.ons.org.br/api/3/action/package_search?q={termo_busca}"
    
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            resultados = response.json().get('result', {}).get('results', [])
            
            if resultados:
                print("\033[92mSUCESSO\033[0m")
                # Lista o título amigável e o ID técnico (que precisamos)
                for r in resultados[:3]: # Mostrando apenas os 3 primeiros
                    print(f"Nome: {r.get('title')}")
                    print(f"ID Exato: {r.get('name')}\n")
            else:
                print("\033[91mFALHA: Nenhum dataset encontrado\033[0m")
        else:
            print(f"\033[91mFALHA: HTTP {response.status_code}\033[0m")
            
    except Exception as e:
        print(f"\033[91mFALHA: {e}\033[0m")

# Vamos pesquisar pela palavra-chave
procurar_id_dataset("geracao")