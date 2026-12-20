---
id: politica_garantia_reposicion
seccion: Mesa de Ayuda - Garantías y Bajas
roles: [soporte, tecnico_it, admin]
---
# Garantía de Marca y Reposición por Baja
- **Garantía vigente (`garantia_marca`):** Si el equipo está dentro del período de garantía oficial y presenta falla de hardware de fábrica (como líneas verticales o parpadeo en pantalla sin golpes ni líquidos), se deriva a garantía de marca.
- **Reposición por baja (`reposicion_baja`):** Si el equipo está fuera de garantía, tiene daño severo (ej. derrame de líquido con mother dañado o presupuesto superior a la reposición) y existe `stock_disponible > 0` sin reservar, se asigna reposición por baja indicando serie candidata o `N/A` si aún no se asignó serie en sistema.
- **Escalamiento (`escalar_coordinador`):** Si el stock disponible es 0, el diagnóstico está incompleto/ambiguo o la consulta es ajena a siniestros de notebooks, se escala a coordinador con `requiere_aprobacion_humana = true`.