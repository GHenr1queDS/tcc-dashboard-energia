import requests

def extrair_links_oficiais():
    # Os IDs originais + os IDs horários
    datasets = ["carga-energia", "cmo-semanal", "curva-carga-horaria", "cmo-semi-horario"]
    links_encontrados = {}

    for dataset in datasets:
        url = f"https://dados.ons.org.br/api/3/action/package_show?id={dataset}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                recursos = response.json().get('result', {}).get('resources', [])
                # Filtra apenas o formato CSV
                links_csv = [r['url'] for r in recursos if r['format'].upper() == 'CSV']
                
                if links_csv:
                    # Pegando sempre o primeiro CSV da lista (o histórico consolidado)
                    link = links_csv[0]
                    print(f"\033[92mSUCESSO\033[0m")
                    print(f"{dataset}: {link}\n")
                    links_encontrados[dataset] = link
                else:
                    print(f"\033[91mFALHA\033[0m")
                    print(f"{dataset}: CSV nao encontrado\n")
            else:
                print(f"\033[91mFALHA\033[0m")
                print(f"{dataset}: HTTP {response.status_code}\n")
        except Exception as e:
            print(f"\033[91mFALHA\033[0m")
            print(f"{dataset}: Erro de conexao ({e})\n")
            
    return links_encontrados

# Bloco de execução principal
if __name__ == "__main__":
    extrair_links_oficiais()