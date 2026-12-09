import { render } from '@testing-library/react'
import { MemoryRouter, Outlet, Route, Routes } from 'react-router-dom'
import { ConfigProvider } from '../context/ConfigContext'
import { ThemeProvider } from '../context/ThemeContext'
import { ToastProvider } from '../context/ToastContext'

/** Render a page inside the app providers, optionally as an analysis sub-page. */
export function renderPage(ui, { route = '/page', path = '/page', outletContext } = {}) {
  const wrapped = outletContext ? (
    <Route element={<Outlet context={outletContext} />}>
      <Route path={path} element={ui} />
    </Route>
  ) : (
    <Route path={path} element={ui} />
  )
  return render(
    <MemoryRouter initialEntries={[route]}>
      <ThemeProvider>
        <ToastProvider>
          <ConfigProvider>
            <Routes>
              {wrapped}
              <Route path="*" element={<div>navigated</div>} />
            </Routes>
          </ConfigProvider>
        </ToastProvider>
      </ThemeProvider>
    </MemoryRouter>,
  )
}
