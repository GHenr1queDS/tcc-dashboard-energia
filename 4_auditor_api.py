import requests
from datetime import datetime

def auditar_gargalos_ons():
    # Os IDs exatos que alimentam o Dashboard
    datasets = [
        "curva-carga", 
        "cmo-semi-horario", 
        "cmo-semanal", 
        "carga-energia", 
        "geracao-usina-2"
    ]
    
    print("⏳ Rastreador de Atualizações: API do ONS...\n")
    
    for dataset in datasets:
        url = f"https://dados.ons.org.br/api/3/action/package_show?id={dataset}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                # O ONS guarda a data exata da última modificação neste campo
                data_iso = response.json()['result']['metadata_modified']
                
                # Corta os milissegundos e converte para data brasileira
                data_obj = datetime.strptime(data_iso[:19], "%Y-%m-%dT%H:%M:%S")
                data_br = data_obj.strftime("%d/%m/%Y às %H:%M")
                
                print(f"🔹 {dataset.upper()}")
                print(f"   Atualizado pelo ONS em: {data_br}\n")
            else:
                print(f"🔹 {dataset.upper()}: Falha na leitura (HTTP {response.status_code})\n")
        except Exception as e:
            print(f"Erro ao conectar com {dataset}: {e}\n")

if __name__ == "__main__":
    auditar_gargalos_ons()